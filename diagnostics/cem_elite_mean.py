"""Compare bounded CEM's final elite mean with its best sampled plan."""

import hydra
import stable_worldmodel as swm
import torch
from stable_worldmodel.solver.callbacks import Callback

from cem_action_bounds import (
    ActionModel, DiagnosticCEM, arguments, evaluate, load_run, save_result, save_summary,
)

class BestPlan(Callback):
    """Retain the lowest-cost candidate across iterations, separately for each batch."""

    def reset(self):
        super().reset()
        self.actions = []
        self.costs = []

    def start_batch(self):
        super().start_batch()
        self.actions.append(None)
        self.costs.append(None)

    def compute(self, candidates, costs, **state):
        values, indices = costs.min(dim=1)
        plans = candidates[torch.arange(len(values), device=values.device), indices]
        if self.costs[-1] is None:
            self.actions[-1] = plans.clone()
            self.costs[-1] = values.clone()
        else:
            improved = values < self.costs[-1]
            self.actions[-1] = torch.where(improved[:, None, None], plans, self.actions[-1])
            self.costs[-1] = torch.minimum(values, self.costs[-1])


class PlanSelectionCEM(DiagnosticCEM):
    def __init__(self, return_best, **kwargs):
        super().__init__(**kwargs)
        self.return_best = return_best

    @torch.inference_mode()
    def solve(self, info_dict, init_action=None):
        # Keep CEM's sampling and distribution updates; change only the returned plan.
        outputs = swm.solver.CEMSolver.solve(self, info_dict, init_action)
        elite_mean_cost = self.plan_cost(info_dict, outputs['actions']).cpu().tolist()
        recorder = self.callbacks[0]
        best_cost = torch.cat(recorder.costs).cpu().tolist()
        if self.return_best:
            outputs['actions'] = torch.cat(recorder.actions).cpu()
            outputs['costs'] = best_cost
        self.record(info_dict, outputs)
        self.trace[-1]['elite_mean_cost'] = elite_mean_cost
        self.trace[-1]['best_sampled_cost'] = best_cost
        return outputs

def main():
    args = arguments('cem_elite_mean')
    dataset = swm.data.load_dataset(str(args.dataset), keys_to_cache=['action', 'proprio'])
    results = {}
    for seed in args.seeds:
        model, cfg, audit, process = load_run(args, dataset, seed)
        print(f'Seed {seed}: {audit["selected_count"]} recorded held-out cases', flush=True)
        results[seed] = {}
        for arm in ('elite_mean', 'best_candidate'):
            cost_model = ActionModel(model, process['action'], cfg.plan_config.action_block,
                                     bounded=True)
            recorder = BestPlan()
            solver = hydra.utils.instantiate(
                cfg.solver, _target_=PlanSelectionCEM, model=cost_model,
                callbacks=[recorder], return_best=arm == 'best_candidate',
            )
            metrics = evaluate(solver, cfg, audit, dataset, process)
            save_result(args, seed, arm, cfg, audit, metrics, solver.trace)
            results[seed][arm] = metrics
    save_summary(args, results)

if __name__ == '__main__':
    main()
