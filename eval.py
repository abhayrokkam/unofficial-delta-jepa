import os

os.environ["MUJOCO_GL"] = "egl"

import time
from pathlib import Path

import hydra
import numpy as np
import stable_pretraining as spt
import torch
from omegaconf import DictConfig, OmegaConf
from sklearn import preprocessing
from torchvision.transforms import v2 as transforms
import stable_worldmodel as swm

def img_transform(cfg):
    transform = transforms.Compose(
        [
            transforms.ToImage(),
            transforms.ToDtype(torch.float32, scale=True),
            transforms.Normalize(**spt.data.dataset_stats.ImageNet),
            transforms.Resize(size=cfg.eval.img_size),
        ]
    )
    return transform


def select_starts(lengths, episodes, num_eval, goal_offset, seed):
    rng = np.random.default_rng(seed)
    eligible = episodes[lengths[episodes] > goal_offset]
    selected = rng.choice(eligible, size=num_eval, replace=False)
    starts = [int(rng.integers(lengths[ep] - goal_offset)) for ep in selected]
    return selected, starts


def get_dataset(cfg, dataset_name):
    dataset_path = Path(cfg.cache_dir or swm.data.utils.get_cache_dir())
    dataset = swm.data.load_dataset(
        dataset_name, keys_to_cache=cfg.dataset.keys_to_cache, cache_dir=dataset_path,
    )
    return dataset

@hydra.main(version_base=None, config_path="./config/eval", config_name="pusht")
def run(cfg: DictConfig):
    """Evaluate a world model or random policy on goal-conditioned control."""
    assert (
        cfg.plan_config.horizon * cfg.plan_config.action_block <= cfg.eval.eval_budget
    ), "Planning horizon must be smaller than or equal to eval_budget"

    # create world environment
    cfg.world.max_episode_steps = 2 * cfg.eval.eval_budget
    world = swm.World(**cfg.world, image_shape=(224, 224))

    # create the transform
    transform = {
        "pixels": img_transform(cfg),
        "goal": img_transform(cfg),
    }

    dataset = get_dataset(cfg, cfg.eval.dataset_name)
    stats_dataset = dataset  # get_dataset(cfg, cfg.dataset.stats)
    col_name = "episode_idx" if "episode_idx" in dataset.column_names else "ep_idx"
    ep_indices, _ = np.unique(stats_dataset.get_col_data(col_name), return_index=True)

    metadata = None
    if cfg.policy != 'random':
        checkpoint = Path(swm.data.utils.get_cache_dir(sub_folder='checkpoints'), cfg.policy)
        metadata_path = (checkpoint.parent if checkpoint.suffix == '.pt' else checkpoint) / 'training_data.npz'
        if metadata_path.exists():
            metadata = np.load(metadata_path)
            assert cfg.eval.dataset_name == str(metadata['dataset_name'])
            episode_ids = dataset.get_col_data(col_name)[dataset.offsets]
            ep_indices = episode_ids[metadata[cfg.eval.split]]

    process = {}
    for col in cfg.dataset.keys_to_cache:
        if col in ["pixels"]:
            continue
        processor = preprocessing.StandardScaler()
        col_data = stats_dataset.get_col_data(col)
        col_data = col_data[~np.isnan(col_data).any(axis=1)]
        if metadata is not None and col == 'action':
            processor.mean_ = metadata['action_mean']
            processor.scale_ = metadata['action_std']
            processor.var_ = processor.scale_ ** 2
            processor.n_features_in_ = len(processor.mean_)
        else:
            processor.fit(col_data)
        process[col] = processor

        if col != "action":
            process[f"goal_{col}"] = process[col]

    # -- run evaluation
    policy = cfg.get("policy", "random")

    if policy != "random":
        model = swm.wm.utils.load_pretrained(cfg.policy)
        model = model.to("cuda")
        model = model.eval()
        model.requires_grad_(False)
        model.interpolate_pos_encoding = True
        plan_config = OmegaConf.to_container(cfg.plan_config)
        if hasattr(model, 'history_size'):
            plan_config['history_len'] = model.history_size
        config = swm.PlanConfig(**plan_config)
        solver = hydra.utils.instantiate(cfg.solver, model=model)
        policy = swm.policy.WorldModelPolicy(
            solver=solver, config=config, process=process, transform=transform
        )

    else:
        policy = swm.policy.RandomPolicy()

    results_path = (
        (checkpoint.parent if checkpoint.suffix == '.pt' else checkpoint)
        if cfg.policy != "random"
        else Path(__file__).parent
    )

    # Sample one start from each distinct held-out trajectory.
    episode_ids = dataset.get_col_data(col_name)[dataset.offsets]
    episode_ordinals = np.flatnonzero(np.isin(episode_ids, ep_indices))
    selected, eval_start_idx = select_starts(
        dataset.lengths, episode_ordinals, cfg.eval.num_eval,
        cfg.eval.goal_offset_steps, cfg.seed,
    )
    eval_episodes = episode_ids[selected]

    world.set_policy(policy)

    results_path.mkdir(parents=True, exist_ok=True)

    start_time = time.time()
    metrics = world.evaluate(
        dataset=dataset,
        start_steps=eval_start_idx,
        goal_offset=cfg.eval.goal_offset_steps,
        eval_budget=cfg.eval.eval_budget,
        episodes_idx=eval_episodes.tolist(),
        callables=OmegaConf.to_container(cfg.eval.get("callables"), resolve=True),
        video=results_path,
    )
    end_time = time.time()
    
    print(metrics)

    results_path = results_path / cfg.output.filename
    results_path.parent.mkdir(parents=True, exist_ok=True)

    with results_path.open("a") as f:
        f.write("\n")  # separate from previous runs

        f.write("==== CONFIG ====\n")
        f.write(OmegaConf.to_yaml(cfg))
        f.write("\n")

        f.write("==== RESULTS ====\n")
        f.write(f"metrics: {metrics}\n")
        f.write(f"evaluation_time: {end_time - start_time} seconds\n")


if __name__ == "__main__":
    run()
