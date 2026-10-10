import os

os.environ["MUJOCO_GL"] = "egl"

import json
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
    eligible = np.sort(episodes[lengths[episodes] >= goal_offset + 1])
    if num_eval < 1 or num_eval > len(eligible):
        raise ValueError(
            f'Requested {num_eval} evaluation trajectories; available {len(eligible)} '
            f'of {len(episodes)} at goal_offset_steps={goal_offset} '
            f'(minimum length {goal_offset + 1}). Set eval.num_eval explicitly '
            'to a positive count no larger than availability. '
        )
    rng = np.random.default_rng(seed)
    selected = rng.choice(eligible, size=num_eval, replace=False)
    starts = [int(rng.integers(lengths[ep] - goal_offset)) for ep in selected]
    return selected, starts


def resolve_checkpoint(policy):
    checkpoint = (swm.data.utils.get_cache_dir(sub_folder='checkpoints') / policy).resolve()
    if checkpoint.is_dir():
        weights = sorted(checkpoint.glob('*.pt'))
        if len(weights) != 1:
            raise ValueError(f'{checkpoint}: supply the path to one exported .pt checkpoint.')
        checkpoint = weights[0]
    if not checkpoint.is_file():
        raise FileNotFoundError(f'Checkpoint not found: {checkpoint}. Check policy and STABLEWM_HOME.')
    return checkpoint


def load_split_metadata(path, checkpoint, dataset, dataset_name):
    if not path.is_file():
        raise FileNotFoundError(
            f'Held-out evaluation requires split metadata. Checkpoint: {checkpoint}; '
            f'attempted metadata: {path}. Keep training_data.npz beside the exported '
            'weights or supply eval.metadata_path=/absolute/path/to/training_data.npz.'
        )
    with np.load(path, allow_pickle=False) as saved:
        required = {'train', 'val', 'test', 'action_mean', 'action_std', 'dataset_name'}
        missing = required - set(saved.files)
        if missing:
            raise ValueError(f'{path}: missing metadata fields {sorted(missing)}.')
        metadata = {key: saved[key].copy() for key in required}
    if metadata['dataset_name'].ndim != 0 or str(metadata['dataset_name']) != dataset_name:
        raise ValueError(
            f'{path}: dataset mismatch: saved {metadata["dataset_name"]!s}, '
            f'requested {dataset_name}. Use the original dataset name/path and its '
            'matching manifest; legacy metadata cannot verify a different dataset.'
        )
    for split in ('train', 'val', 'test'):
        episodes = metadata[split]
        if (episodes.ndim != 1 or not np.issubdtype(episodes.dtype, np.integer)
                or np.any(episodes < 0) or np.any(episodes >= len(dataset.lengths))
                or len(np.unique(episodes)) != len(episodes)):
            raise ValueError(f'{path}: {split} must contain unique, in-range integer episode ordinals.')
    for left, right in (('train', 'val'), ('train', 'test'), ('val', 'test')):
        if np.intersect1d(metadata[left], metadata[right]).size:
            raise ValueError(f'{path}: overlapping {left}/{right} trajectories.')
    action_dim = dataset.get_dim('action')
    for field in ('action_mean', 'action_std'):
        values = metadata[field]
        if (values.shape != (action_dim,) or not np.issubdtype(values.dtype, np.number)
                or not np.isrealobj(values) or not np.isfinite(values).all()):
            raise ValueError(f'{path}: {field} must contain {action_dim} finite real action statistics.')
    if np.any(metadata['action_std'] <= 0):
        raise ValueError(f'{path}: action_std must be positive.')
    return metadata


def prepare_evaluation(cfg, dataset):
    """Resolve and validate the population before allocating a model or environments."""
    checkpoint = metadata_path = metadata = None
    split = cfg.eval.split
    if split not in ('val', 'test', 'dataset'):
        raise ValueError('eval.split must be val, test, or the explicit dataset-wide opt-in dataset.')
    if cfg.policy == 'random':
        episodes = np.arange(len(dataset.lengths))
        scope = 'random_policy_dataset'
    else:
        checkpoint = resolve_checkpoint(cfg.policy)
        metadata_path = Path(cfg.eval.metadata_path or checkpoint.parent / 'training_data.npz').resolve()
        if split != 'dataset' or cfg.eval.metadata_path or metadata_path.exists():
            metadata = load_split_metadata(metadata_path, checkpoint, dataset, cfg.eval.dataset_name)
        episodes = metadata[split] if split != 'dataset' else np.arange(len(dataset.lengths))
        scope = 'held_out' if split != 'dataset' else 'dataset_potentially_overlapping_training'
    try:
        selected, starts = select_starts(
            dataset.lengths, episodes, cfg.eval.num_eval,
            cfg.eval.goal_offset_steps, cfg.eval.case_seed,
        )
    except ValueError as error:
        raise ValueError(
            f'Checkpoint: {checkpoint}; metadata: {metadata_path}; split: {split}. {error}'
        ) from error
    col_name = 'episode_idx' if 'episode_idx' in dataset.column_names else 'ep_idx'
    episode_ids = dataset.get_col_data(col_name)[dataset.offsets]
    if len(np.unique(episode_ids)) != len(dataset.lengths):
        raise ValueError('Dataset episode identifiers must be unique at episode offsets.')
    audit = {
        'checkpoint': str(checkpoint) if checkpoint is not None else None,
        'metadata_path': str(metadata_path) if metadata_path is not None else None,
        'dataset_name': cfg.eval.dataset_name,
        'split': split if scope != 'random_policy_dataset' else 'dataset',
        'scope': scope,
        'potential_training_overlap': scope == 'dataset_potentially_overlapping_training',
        'model_seed': cfg.seed,
        'case_seed': cfg.eval.case_seed,
        'goal_offset_steps': cfg.eval.goal_offset_steps,
        'population_count': len(episodes),
        'eligible_count': int(np.sum(dataset.lengths[episodes] >= cfg.eval.goal_offset_steps + 1)),
        'selected_count': len(selected),
        'episode_ordinals': selected.tolist(),
        'episode_ids': episode_ids[selected].tolist(),
        'start_steps': starts,
    }
    return checkpoint, metadata, audit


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

    dataset = get_dataset(cfg, cfg.eval.dataset_name)
    checkpoint, metadata, audit = prepare_evaluation(cfg, dataset)
    print('Evaluation cases: ' + json.dumps(audit), flush=True)
    results_path = checkpoint.parent if checkpoint is not None else Path(__file__).parent
    results_path.mkdir(parents=True, exist_ok=True)
    with (results_path / 'evaluation_cases.jsonl').open('a') as f:
        f.write(json.dumps(audit) + '\n')

    # Preflight succeeded; allocate exactly the explicitly requested count.
    cfg.world.num_envs = audit['selected_count']
    cfg.world.max_episode_steps = 2 * cfg.eval.eval_budget
    world = swm.World(**cfg.world, image_shape=(224, 224))
    transform = {
        'pixels': img_transform(cfg),
        'goal': img_transform(cfg),
    }

    process = {}
    for col in cfg.dataset.keys_to_cache:
        if col in ["pixels"]:
            continue
        processor = preprocessing.StandardScaler()
        col_data = dataset.get_col_data(col)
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
        model = swm.wm.utils.load_pretrained(str(checkpoint))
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

    world.set_policy(policy)

    start_time = time.time()
    metrics = world.evaluate(
        dataset=dataset,
        start_steps=audit['start_steps'],
        goal_offset=cfg.eval.goal_offset_steps,
        eval_budget=cfg.eval.eval_budget,
        episodes_idx=audit['episode_ids'],
        callables=OmegaConf.to_container(cfg.eval.get("callables"), resolve=True),
        video=results_path,
    )
    end_time = time.time()
    
    metrics.update(
        evaluation_scope=audit['scope'], evaluated_count=audit['selected_count'],
        eligible_count=audit['eligible_count'], goal_offset_steps=audit['goal_offset_steps'],
        potential_training_overlap=audit['potential_training_overlap'],
    )
    print(metrics)

    results_path = results_path / cfg.output.filename
    results_path.parent.mkdir(parents=True, exist_ok=True)

    with results_path.open("a") as f:
        f.write("\n")  # separate from previous runs

        f.write("==== CONFIG ====\n")
        f.write(OmegaConf.to_yaml(cfg))
        f.write("\n")

        f.write("==== EVALUATION CASES ====\n")
        f.write(json.dumps(audit) + "\n")
        f.write("==== RESULTS ====\n")
        f.write(f"metrics: {metrics}\n")
        f.write(f"evaluation_time: {end_time - start_time} seconds\n")


if __name__ == "__main__":
    run()
