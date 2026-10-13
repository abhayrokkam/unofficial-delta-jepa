"""Compare original CEM with candidates bounded to executable Two-Room actions."""

import os

os.environ["MUJOCO_GL"] = "egl"

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import hydra
import numpy as np
import stable_worldmodel as swm
import torch
from omegaconf import OmegaConf
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from eval import img_transform, prepare_evaluation


def arguments(name):
    parser = argparse.ArgumentParser(description=__doc__ if name == 'cem_action_bounds' else
        'Compare bounded CEM elite means with its best sampled plans.')
    parser.add_argument('--campaign', type=Path, default=REPO.parent / 'experiments' /
                        'delta_jepa_tworoom_normalized_3seeds')
    parser.add_argument('--dataset', type=Path, default=REPO.parent / 'datasets/tworoom.h5')
    parser.add_argument('--seeds', type=int, nargs='+', default=[3072, 3073, 3074])
    parser.add_argument('--episode-id', type=int, help='Only this recorded case (quick diagnostic).')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--output-dir', type=Path, default=REPO.parent / 'experiments' /
                        f'{name}_{datetime.now():%Y%m%d-%H%M%S}')
    args = parser.parse_args()
    args.output_dir = args.output_dir.resolve()
    if args.output_dir.is_relative_to(args.campaign.resolve()):
        raise ValueError('Use a new output directory outside the original campaign.')
    args.output_dir.mkdir(parents=True, exist_ok=False)
    return args


def load_run(args, dataset, seed):
    name = f'delta_jepa_tworoom_normalized_{seed}'
    export = args.campaign / name / 'worldmodel/checkpoints' / name
    recorded = [json.loads(line) for line in (export / 'evaluation_cases.jsonl').read_text().splitlines()]
    recorded = next(case for case in reversed(recorded) if case['selected_count'] == 303)
    with hydra.initialize_config_dir(config_dir=str(REPO / 'config/eval'), version_base=None):
        cfg = hydra.compose(config_name='tworoom')
    cfg.seed = seed
    cfg.policy = str((export / 'weights_epoch_50.pt').resolve())
    cfg.eval.metadata_path = str((export / 'training_data.npz').resolve())
    cfg.eval.dataset_name = recorded['dataset_name']
    cfg.eval.num_eval = 303
    cfg.eval.case_seed = recorded['case_seed']
    cfg.eval.goal_offset_steps = recorded['goal_offset_steps']
    cfg.eval.eval_budget = 150
    checkpoint, metadata, audit = prepare_evaluation(cfg, dataset)
    for field in ('split', 'scope', 'case_seed', 'goal_offset_steps', 'eligible_count',
                  'episode_ordinals', 'episode_ids', 'start_steps'):
        if audit[field] != recorded[field]:
            raise ValueError(f'{export}: {field} differs from the recorded 303-case evaluation.')
    audit['loaded_dataset_path'] = str(args.dataset.resolve())
    audit['reference_selected_count'] = 303
    if args.episode_id is not None:
        index = audit['episode_ids'].index(args.episode_id)
        for field in ('episode_ordinals', 'episode_ids', 'start_steps'):
            audit[field] = [audit[field][index]]
        audit['selected_count'] = 1
    cfg.world.num_envs = audit['selected_count']
    cfg.world.max_episode_steps = 2 * cfg.eval.eval_budget
    cfg.solver.device = args.device
    process = {}
    for col in cfg.dataset.keys_to_cache:
        processor = StandardScaler()
        if col == 'action':
            processor.mean_ = metadata['action_mean']
            processor.scale_ = metadata['action_std']
            processor.var_ = processor.scale_ ** 2
            processor.n_features_in_ = len(processor.mean_)
        else:
            values = dataset.get_col_data(col)
            processor.fit(values[~np.isnan(values).any(axis=1)])
            process[f'goal_{col}'] = processor
        process[col] = processor
    model = swm.wm.utils.load_pretrained(str(checkpoint)).to(args.device).eval()
    model.requires_grad_(False)
    model.interpolate_pos_encoding = True
    return model, cfg, audit, process


class ActionModel(torch.nn.Module):
    """Clamp scored candidates in place so CEM also fits its elites to those actions."""

    def __init__(self, model, scaler, action_block, bounded):
        super().__init__()
        self.model = model
        self.bounded = bounded
        device = next(model.parameters()).device
        self.register_buffer('action_mean', torch.as_tensor(scaler.mean_, device=device,
                             dtype=torch.float32).repeat(action_block))
        self.register_buffer('action_std', torch.as_tensor(scaler.scale_, device=device,
                             dtype=torch.float32).repeat(action_block))

    def set_bounds(self, action_space, action_block):
        low = torch.as_tensor(action_space.low[0], device=self.action_mean.device).repeat(action_block)
        high = torch.as_tensor(action_space.high[0], device=self.action_mean.device).repeat(action_block)
        self.low = (low - self.action_mean) / self.action_std
        self.high = (high - self.action_mean) / self.action_std

    def get_cost(self, info, candidates):
        if self.bounded:
            candidates.clamp_(min=self.low, max=self.high)
        return self.model.get_cost(info, candidates)


class DiagnosticCEM(swm.solver.CEMSolver):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.trace = []

    def configure(self, **kwargs):
        super().configure(**kwargs)
        self.model.set_bounds(kwargs['action_space'], kwargs['config'].action_block)

    def plan_cost(self, info, actions):
        costs = []
        for start in range(0, len(actions), self.batch_size):
            stop = start + self.batch_size
            expanded = {key: value[start:stop].to(self.device).unsqueeze(1)
                        for key, value in info.items()
                        if torch.is_tensor(value) and key != '_case_id'}
            costs.append(self.model.model.get_cost(
                expanded, actions[start:stop].to(self.device).unsqueeze(1),
            )[:, 0])
        return torch.cat(costs)

    def record(self, info, outputs):
        actions = outputs['actions'].to(self.device)
        clipped = actions.clamp(min=self.model.low, max=self.model.high)
        physical = actions * self.model.action_std + self.model.action_mean
        changed = (actions - clipped).abs() > 1e-6
        self.trace.append({
            'episode_ids': info['_case_id'].tolist(),
            'imagined_cost': self.plan_cost(info, actions).cpu().tolist(),
            'clipped_plan_cost': self.plan_cost(info, clipped).cpu().tolist(),
            'out_of_bounds_fraction': changed.float().mean(dim=(1, 2)).cpu().tolist(),
            'max_abs_physical_action': physical.abs().amax(dim=(1, 2)).cpu().tolist(),
            'normalized_plan': actions.cpu().tolist(),
        })
        return outputs

    @torch.inference_mode()
    def solve(self, info_dict, init_action=None):
        return self.record(info_dict, super().solve(info_dict, init_action))


class CasePolicy(swm.policy.WorldModelPolicy):
    def __init__(self, episode_ids, **kwargs):
        super().__init__(**kwargs)
        self.episode_ids = torch.tensor(episode_ids)

    def _prepare_info(self, info):
        prepared = super()._prepare_info(info)
        prepared['_case_id'] = self.episode_ids
        return prepared


def evaluate(solver, cfg, audit, dataset, process):
    plan = OmegaConf.to_container(cfg.plan_config, resolve=True)
    plan['history_len'] = solver.model.model.history_size
    policy = CasePolicy(
        audit['episode_ids'], solver=solver, config=swm.PlanConfig(**plan), process=process,
        transform={'pixels': img_transform(cfg), 'goal': img_transform(cfg)},
    )
    world = swm.World(**cfg.world, image_shape=(224, 224))
    try:
        world.set_policy(policy)
        metrics = world.evaluate(
            dataset=dataset, episodes_idx=audit['episode_ids'], start_steps=audit['start_steps'],
            goal_offset=cfg.eval.goal_offset_steps, eval_budget=cfg.eval.eval_budget,
            callables=OmegaConf.to_container(cfg.eval.callables, resolve=True), video=None,
        )
    finally:
        world.close()
    return {key: value.tolist() if isinstance(value, np.ndarray) else value
            for key, value in metrics.items()}


def save_result(args, seed, arm, cfg, audit, metrics, trace):
    result = {'arm': arm, 'cases': audit, 'metrics': metrics, 'plans': trace,
              'plan_config': OmegaConf.to_container(cfg.plan_config, resolve=True),
              'solver_config': OmegaConf.to_container(cfg.solver, resolve=True,
                                                    throw_on_missing=False),
              'eval_budget': cfg.eval.eval_budget,
              'rng_note': 'Fresh seeded CEM; not a replay of the original benchmark candidates.'}
    path = args.output_dir / f'seed-{seed}-{arm}.json'
    path.write_text(json.dumps(result, indent=2) + '\n')
    print(f'{path}: {metrics["success_rate"]:.2f}% ({audit["selected_count"]} cases)', flush=True)


def save_summary(args, results):
    summary = {'per_seed': results, 'mean_and_population_sd': {}}
    for arm in next(iter(results.values())):
        rates = [result[arm]['success_rate'] for result in results.values()]
        summary['mean_and_population_sd'][arm] = {'mean': float(np.mean(rates)),
                                                 'sd': float(np.std(rates))}
    (args.output_dir / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary['mean_and_population_sd']), flush=True)


def main():
    args = arguments('cem_action_bounds')
    dataset = swm.data.load_dataset(str(args.dataset), keys_to_cache=['action', 'proprio'])
    results = {}
    for seed in args.seeds:
        model, cfg, audit, process = load_run(args, dataset, seed)
        print('Evaluation cases: ' + json.dumps(audit), flush=True)
        results[seed] = {}
        for arm in ('original', 'bounded'):
            cost_model = ActionModel(model, process['action'], cfg.plan_config.action_block,
                                     bounded=arm == 'bounded')
            solver = hydra.utils.instantiate(cfg.solver, _target_=DiagnosticCEM, model=cost_model)
            metrics = evaluate(solver, cfg, audit, dataset, process)
            save_result(args, seed, arm, cfg, audit, metrics, solver.trace)
            results[seed][arm] = metrics
    save_summary(args, results)


if __name__ == '__main__':
    main()
