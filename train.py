import os
import shutil
from functools import partial
from pathlib import Path

import hydra
import lightning as pl
import numpy as np
import stable_pretraining as spt
import stable_worldmodel as swm
import torch
from lightning.pytorch.loggers import WandbLogger
from omegaconf import OmegaConf, open_dict

from module import SIGReg
from utils import (
    ActionPreprocessor, fit_action_stats, split_trajectories, load_training_data, require_new_export_directory,
    get_column_normalizer, get_img_preprocessor, SaveCkptCallback,
)


def lejepa_forward(self, batch, stage, cfg):
    """encode observations, predict next states, compute losses."""

    ctx_len = cfg.history_size
    n_preds = cfg.num_preds
    lambd = cfg.loss.sigreg.weight

    # Replace NaN values with 0 (occurs at sequence boundaries)
    batch["action"] = torch.nan_to_num(batch["action"], 0.0)

    output = self.model.encode(batch)

    emb = output["emb"]  # (B, T, D)
    act_emb = output["act_emb"]

    ctx_emb = emb[:, :ctx_len]
    ctx_act = act_emb[:, : ctx_len]

    tgt_emb = emb[:, n_preds:] # label
    pred_emb = self.model.predict(ctx_emb, ctx_act) # pred

    # LeWM loss
    output["pred_loss"] = (pred_emb - tgt_emb).pow(2).mean()
    output["sigreg_loss"]= self.sigreg(emb.transpose(0, 1))
    output["loss"] = output["pred_loss"] + lambd * output["sigreg_loss"]  

    losses_dict = {f"{stage}/{k}": v.detach() for k, v in output.items() if "loss" in k}
    self.log_dict(losses_dict, on_step=True, sync_dist=True)
    return output

def delta_jepa_forward(self, batch, stage, cfg):
    batch['action'] = torch.nan_to_num(batch['action'], 0.0)
    output = self.model.encode(batch)
    output.update(self.model.losses(output, batch['action'], cfg.loss.action.weight))
    self.log_dict(
        {f'{stage}/{k}': v.detach() for k, v in output.items() if 'loss' in k},
        on_step=True, sync_dist=True,
    )
    return output


@hydra.main(version_base=None, config_path="./config/train", config_name="delta_jepa")
def run(cfg):
    #########################
    ##       dataset       ##
    #########################

    pl.seed_everything(cfg.seed, workers=True)
    is_delta = cfg.loss.get('action') is not None
    if is_delta:
        export_dir = Path(swm.data.utils.get_cache_dir(sub_folder='checkpoints'), cfg.output_model_name)
        require_new_export_directory(export_dir)
    dataset_cfg = OmegaConf.to_container(cfg.data.dataset, resolve=True)
    dataset_name = dataset_cfg.pop("name")
    cache_dir = os.environ.get("LOCAL_DATASET_DIR", None)
    dataset = swm.data.load_dataset(
        dataset_name, transform=None, cache_dir=cache_dir, **dataset_cfg
    )
    transforms = [get_img_preprocessor(source='pixels', target='pixels', img_size=cfg.img_size)]
    rnd_gen = torch.Generator().manual_seed(cfg.seed)
    if is_delta:
        metadata_path = cfg.training_metadata_path
        if metadata_path:
            subsets, splits, mean, std = load_training_data(metadata_path, dataset, dataset_name)
        else:
            subsets, splits = split_trajectories(
                dataset, cfg.val_trajectories, cfg.test_trajectories, cfg.split_seed,
                goal_offset_steps=cfg.data.goal_offset_steps,
            )
            mean, std = fit_action_stats(dataset, splits['train'])
        train_set, val_set = subsets['train'], subsets['val']
        transforms.append(ActionPreprocessor(mean, std))
        export_dir.mkdir(parents=True, exist_ok=True)
        if metadata_path:
            shutil.copyfile(metadata_path, export_dir / 'training_data.npz')
        else:
            np.savez(
                export_dir / 'training_data.npz', **splits,
                action_mean=mean.numpy(), action_std=std.numpy(),
                dataset_name=dataset_name,
            )
    else:
        for col in cfg.data.dataset.keys_to_load:
            if not col.startswith('pixels'):
                transforms.append(get_column_normalizer(dataset, col, col))
        train_set, val_set = spt.data.random_split(
            dataset, lengths=[cfg.train_split, 1 - cfg.train_split], generator=rnd_gen,
        )

    with open_dict(cfg):
        raw_action_dim = dataset.get_dim('action')
        action_dim = cfg.data.dataset.frameskip * raw_action_dim
        cfg.model.action_encoder.input_dim = action_dim
        if is_delta:
            cfg.model.action_decoder.action_dim = (
                raw_action_dim if cfg.model.action_decoder.get('raw_actions', False) else action_dim
            )

    dataset.transform = spt.data.transforms.Compose(*transforms)

    train = torch.utils.data.DataLoader(train_set, **cfg.loader,shuffle=True, drop_last=True, generator=rnd_gen)
    val = torch.utils.data.DataLoader(val_set, **cfg.loader, shuffle=False, drop_last=False)
    
    ##############################
    ##       model / optim      ##
    ##############################

    world_model = hydra.utils.instantiate(cfg.model)

    optimizers = {
        'model_opt': {
            "modules": 'model',
            "optimizer": dict(cfg.optimizer),
            "scheduler": {"type": "LinearWarmupCosineAnnealingLR"},
            "interval": "epoch",
        },
    }

    data_module = spt.data.DataModule(train=train, val=val)
    world_model = spt.Module(
        model = world_model,
        forward=partial(delta_jepa_forward if is_delta else lejepa_forward, cfg=cfg),
        optim=optimizers,
        **({} if is_delta else {'sigreg': SIGReg(**cfg.loss.sigreg.kwargs)}),
    )

    ##########################
    ##       training       ##
    ##########################

    run_id = cfg.get("subdir") or ""
    run_dir = Path(swm.data.utils.get_cache_dir(sub_folder='checkpoints'), run_id)

    logger = None
    if cfg.wandb.enabled:
        logger = WandbLogger(**cfg.wandb.config)
        logger.log_hyperparams(OmegaConf.to_container(cfg))

    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.yaml", "w") as f:
        OmegaConf.save(cfg, f)

    object_dump_callback = SaveCkptCallback(
        run_name=cfg.output_model_name, cfg=cfg.model, epoch_interval=1,
    )

    trainer = pl.Trainer(
        **cfg.trainer,
        default_root_dir=str(run_dir),
        callbacks=[object_dump_callback],
        num_sanity_val_steps=1,
        logger=logger,
        enable_checkpointing=True,
    )

    ckpt_path = run_dir / f"{cfg.output_model_name}_weights.ckpt"
    manager = spt.Manager(
        trainer=trainer,
        module=world_model,
        data=data_module,
        seed=cfg.seed,
        ckpt_path=cfg.get('ckpt_path') if is_delta else (ckpt_path if ckpt_path.exists() else None),
    )

    manager()
    return


if __name__ == "__main__":
    run()
