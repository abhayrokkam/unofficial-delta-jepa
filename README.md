# Delta-JEPA on LeWM: An Unofficial Reimplementation

Released under the MIT License. An independent research implementation of **Delta-JEPA: Learning Action-Sensitive World Models via Latent Difference Decoding**, built on the LeWorldModel (LeWM) codebase.

[Delta-JEPA paper](https://arxiv.org/html/2606.31232v1) · [LeWM paper](https://arxiv.org/html/2603.19312v1) · [LeWM code](https://github.com/lucas-maes/le-wm)

This repository follows the Delta-JEPA paper as its primary specification. It is an independent reimplementation. Details absent from the paper are documented separately from the published method, including the decisions made to integrate it with LeWM.

## Introduction

LeWM learns visual world models directly from pixels using a shared trainable encoder and an action-conditioned latent dynamics predictor. Its prediction objective is regularized with **SIGReg**, which encourages a non-collapsed, Gaussian latent distribution.

Delta-JEPA replaces SIGReg with a **Latent Difference Action Decoder (LDAD)**. LDAD reconstructs executed actions from the change between encoded observations. This discourages collapse because identical endpoint embeddings would yield an uninformative displacement, and encourages latent transitions that retain information about their actions.

For encoded observations and a predicted next representation:

$$
z_t = f_\theta(o_t), \qquad \hat z_{t+1} = P_\phi(z_t, a_t).
$$

The multi-step action decoder receives only the endpoint displacement:

$$
\Delta z_{t,N} = z_{t+N} - z_t, \qquad
[\hat a_t^{\mathrm{norm}}, \ldots, \hat a_{t+N-1}^{\mathrm{norm}}] = D_\Theta(\Delta z_{t,N}).
$$

**LDAD predicts the entire action sequence simultaneously.** Its non-causal Transformer processes $N$ learned action queries together, with the displacement injected through Adaptive Layer Normalization (AdaLN). Each query has an ordered output slot; an earlier predicted action is not fed back to generate the next one. The forward dynamics predictor remains causal and is used autoregressively for planning.

This implementation standardizes executed-action targets as `a_normalized = (a - action_mean) / action_std`, using the same training statistics as the forward predictor. Standardization is applied
per action dimension before frame-skip blocks are packed, consistently in training and loss validation. The decoder receives only latent displacement. The paper's ambiguity about numerical normalization and its measured effect are discussed in [Ablations](#ablations).

Training combines two mean-squared errors:

$$
\mathcal L = \mathcal L_{\mathrm{pred}} + \lambda\mathcal L_{\mathrm{action}}
$$

Both objectives train the shared encoder end to end with $\lambda = 10$. Delta-JEPA uses no SIGReg, pixel reconstruction, EMA target encoder, frozen pretrained encoder, or stop-gradient training branch. LDAD is used during training; control uses the encoder, forward predictor, and latent-space planning cost. See the [paper's method section](https://arxiv.org/html/2606.31232v1#S3) for further published formulation.

### Architecture

| Component | Configuration |
| --- | --- |
| Visual encoder | Randomly initialized ViT-Tiny; LeWM's patch size 14 and 192-dimensional CLS-based representation |
| Dynamics predictor | 6-layer causal Transformer; 16 heads, head dimension 64, FFN dimension 2048; AdaLN action conditioning |
| LDAD | 3-layer non-causal Transformer; 5 learned queries, 8 heads, head dimension 64, FFN dimension 512; AdaLN displacement conditioning |

The predictor and LDAD layer/head/FFN counts, ViT-Tiny initialization, and five-query decoder follow Delta-JEPA. Encoder patch size and representation details are inherited from LeWM. The undecided decoder internals are listed below.

## Installation

```bash
uv sync 
source .venv/bin/activate
```

### Datasets and storage

Datasets are supplied separately: [Official LeWM Data](https://huggingface.co/collections/quentinll/lewm). Training accepts compatible local HDF5 or Lance datasets containing pixels, continuous actions, and episode boundaries. Evaluation also needs the task-specific state columns referenced by the callables in each evaluation configuration.

Use an absolute dataset path to make the selected file explicit. For storage outside the default stable-worldmodel cache, set:

```bash
export STABLEWM_HOME=/absolute/path/to/storage
```

`STABLEWM_HOME` controls stable-worldmodel dataset/checkpoint storage. Training also accepts `LOCAL_DATASET_DIR` as a dataset cache root; evaluation accepts the corresponding `cache_dir` override. With absolute dataset paths, neither dataset cache override is needed. The training framework also manages its own run/checkpoint cache.

## Training

Delta-JEPA is the default training configuration. For Push-T:

```bash
export DATASET=/absolute/path/to/pusht_expert_train.h5

python train.py \
  data=pusht \
  data.dataset.name="$DATASET" \
  output_model_name=delta_jepa_pusht
```

Select `tworoom`, `reacher`, or `cube` and supply the matching dataset path to train another task. Use a distinct `output_model_name` for each task and seed.

### Training defaults

| Setting | Value | Basis |
| --- | --- | --- |
| Epochs | 50 | Delta-JEPA paper |
| Learning rate | `5e-5` | Delta-JEPA paper |
| Action loss weight | `10.0` | Delta-JEPA paper |
| LDAD targets | Z-scored executed actions, sharing predictor mean/std | Implementation choice; see [Ablations](#ablations) |
| Validation / test split | 50 / 500 whole trajectories | Delta-JEPA paper |
| Batch size | 128 | Inherited LeWM setting |
| Optimizer / weight decay | AdamW / `1e-3` | Inherited LeWM setting |
| LDAD horizon | 5 model steps (25 environment steps) | Retained after the [temporal-horizon ablation](#ldad-temporal-horizon-five-raw-actions) |
| Observations per window | 6 | Minimum sampled window for the selected LDAD horizon |
| Predictor history | 1 for Two-Room; 3 for other tasks | LeWM task defaults |

Each export directory contains:

```text
$STABLEWM_HOME/checkpoints/<output_model_name>/
├── config.json
├── training_data.npz
├── weights_epoch_1.pt
├── ...
└── weights_epoch_50.pt
```

The original LeWM training objective remains available:

```bash
python train.py --config-name=lewm \
  data=pusht \
  data.dataset.name="$DATASET" \
  output_model_name=lewm_pusht \
  subdir=lewm_pusht
```

LeWM uses its own training configuration and window split; this command does not make its protocol identical to the Delta-JEPA trajectory split. 

## Evaluation

Evaluate the exported model with the matching task configuration and **exactly the same dataset name/path string used during training**:

```bash
python eval.py --config-name=pusht \
  policy=delta_jepa_pusht/weights_epoch_50.pt \
  eval.dataset_name="$DATASET"
```

The `policy` path is relative to stable-worldmodel's checkpoint directory; an absolute path to the exported `.pt` file also works. By default, it requests 500 distinct test trajectories. For existing Two-Room splits with only 303 eligible trajectories, values were explicitly set: `eval.num_eval=303` and `eval.case_seed=42`.

For the 50-trajectory validation split:

```bash
python eval.py --config-name=pusht \
  policy=delta_jepa_pusht/weights_epoch_50.pt \
  eval.dataset_name="$DATASET" \
  eval.split=val \
  eval.num_eval=50
```

Control uses the Cross-Entropy Method (CEM): 300 candidate sequences, 30 elites, initial variance scale 1, and a five-model-step horizon. It runs 30 CEM iterations for Push-T and 10 for the other tasks. Five frame-skipped model steps correspond to 25 environment actions; the complete plan is executed before replanning.

| Task | Goal offset, raw steps | Evaluation budget, raw steps |
| --- | --- | --- |
| Push-T, Reacher, Cube | 25 | 50 |
| Two-Room | 100 | 150 |

These planning settings follow LeWM. Evaluation writes the resolved evaluation configuration, metrics, and videos beside the selected model export.

### Two-Room results

The **normalized LDAD-target** models were trained from scratch for seeds 3072, 3073, and 3074 and evaluated at epoch 50 on **303 distinct held-out test trajectories per seed**. Each run reused its original `training_data.npz` [(Ablations)](#ablations) byte-for-byte, preserving the 9,450 / 50 / 500 train/validation/test splits and action normalization statistics. The evaluation episode IDs and their order match the original runs, with case seed `42` and start step `0` for every case. No selected episode overlaps the training split. All 303 eligible test trajectories were evaluated without replacement.

| Training seed | Successful episodes | Failed episodes | Success rate |
| --- | --- | --- | --- |
| 3072 | 264 / 303 | 39 / 303 | 87.13% |
| 3073 | 276 / 303 | 27 / 303 | 91.09% |
| 3074 | 267 / 303 | 36 / 303 | 88.12% |

**Mean success rate: 88.78% ± 1.68 percentage points.** The mean and population standard deviation are computed across the three unrounded seed success rates. These are three model evaluations on the same 303 cases. The paper's exact seed values are not disclosed; 3072–3074 are chosen repository values.

Evaluation used CEM with 300 candidates, 30 elites, 10 iterations, a five-step model horizon, a 100-environment-step goal offset, and a 150-environment-step control budget. Each run loaded `weights_epoch_50.pt`. This is a **reduced-size held-out control evaluation**, not the paper's 500-trajectory benchmark.

#### Example episodes

The clips below are the first successful and first failed cases in the normalized seed-3072 run's recorded evaluation order. Both start at step `0`, with the recorded goal at step `100`. The previews show the final frame; video panels are agent, recorded dataset trajectory, and goal, from left to right. Click a preview or its MP4 link.

| Successful episode | Failed episode |
| --- | --- |
| [![Normalized-target successful Two-Room episode, final frame](assets/tworoom/normalized-seed-3072-env-0-success.png)](assets/tworoom/normalized-seed-3072-env-0-success.mp4) | [![Normalized-target failed Two-Room episode, final frame](assets/tworoom/normalized-seed-3072-env-5-failure.png)](assets/tworoom/normalized-seed-3072-env-5-failure.mp4) |
| Seed 3072 · episode ID `780` · [Watch MP4](assets/tworoom/normalized-seed-3072-env-0-success.mp4) | Seed 3072 · episode ID `4525` · [Watch MP4](assets/tworoom/normalized-seed-3072-env-5-failure.mp4) |

#### Diagnostics

Two planning diagnostics were evaluated first because they require **no retraining**: they reuse the epoch-50 checkpoints and test solver behavior before committing to another controlled training experiment. Both use seeds 3072–3074, the same 303 held-out episode IDs and order, start step `0`, case seed `42`, goal offset `100`, and control budget `150`. Saved splits, action statistics and model weights are unchanged. CEM retains 300 candidates, 30 elites, 10 iterations, and a five-model-step horizon.

##### 1. Imagined versus executed actions

**Why:** The sampled actions from the Gaussian distribution could be out of bounds (Two-Room's executable `[-1, 1]` bounds) and CEM scores these unbounded actions. These actions get clipped right before the execution. The model can therefore assign a low cost to a plan that the agent will execute differently. [The action-bounds diagnostic](diagnostics/cem_action_bounds.py) clamps candidates to the environment bounds, converted using the saved predictor action mean/std, **before model scoring and elite updates**.

| Training seed | Original CEM | Bounded CEM | Net additional successes |
| --- | --- | --- | --- |
| 3072 | 264 / 303 (87.13%) | 267 / 303 (88.12%) | +3 |
| 3073 | 276 / 303 (91.09%) | 271 / 303 (89.44%) | -5 |
| 3074 | 267 / 303 (88.12%) | 268 / 303 (88.45%) | +1 |

Mean success changed from **88.78% ± 1.68 pp** to **88.67% ± 0.56 pp**, a **0.11-percentage-point decrease**. Bounding improved seeds 3072 and 3074 but reduced seed 3073.

##### 2. Loss of a good route through elite averaging

**Why:** CEM averaged the last 30 elites of the tenth iteration for the action that had to be executed in the environment. This average could potentially be worse than one of those individual elites. [The elite-mean diagnostic](diagnostics/cem_elite_mean.py) bounds candidates in both arms and compares the final elite mean with the lowest-cost sampled plan retained across all CEM iterations. Candidate sampling and distribution updates are unchanged; only the returned plan differs.

| Training seed | Bounded elite mean | Bounded best candidate | Net additional successes |
| --- | --- | --- | --- |
| 3072 | 267 / 303 (88.12%) | 270 / 303 (89.11%) | +3 |
| 3073 | 271 / 303 (89.44%) | 280 / 303 (92.41%) | +9 |
| 3074 | 268 / 303 (88.45%) | 274 / 303 (90.43%) | +6 |

Mean success increased from **88.67% ± 0.56 pp** to **90.65% ± 1.36 pp**, an improvement of **1.98 percentage points**. Relative to original CEM, **bounding plus best-candidate retention** improved the mean by **1.87 percentage points**.

#### Evaluation protocol and comparison with the paper

The Delta-JEPA paper reports control evaluation on 500 held-out test trajectories. This reproduction evaluates each of the three trained models on the same **303 held-out trajectories**, using a 100-step goal offset and a 150-step control budget.

The reduced evaluation population arises from a difference between training-window and control-evaluation eligibility. The original split was constructed using the training reader’s minimum requirement of 30 raw timestep rows for six observations with frame skip five. Two-Room control evaluation requires at least 101 observations to provide the recorded goal at a 100-step offset. Of the 500 reserved test trajectories, only 303 satisfy this requirement.

The original splits and action statistics were retained. Evaluation used all 303 eligible test trajectories without replacement, with no trajectories drawn from the training population. These results therefore measure held-out control performance, but use a smaller evaluation population than the paper’s benchmark.

#### Learning-rate schedule

Training retains LeWM’s `LinearWarmupCosineAnnealingLR` schedule: approximately 1% linear warmup followed by cosine decay to zero under the installed `stable-pretraining` defaults. The configured learning rate of `5e-5` is the peak learning rate.

This schedule was retained to preserve the underlying LeWM training procedure while adopting Delta-JEPA’s reported learning rate and 50-epoch training duration. The Delta-JEPA paper does not specify a warmup duration or learning-rate decay schedule. Consequently, the inherited schedule is an implementation choice rather than a confirmed author setting, and its equivalence to the paper’s training procedure remains unverified.

## Undetermined implementation choices

The paper is the ground truth, but it does not specify every implementation detail. The following choices make the current reproduction concrete; they are not presented as recovered author settings.

| Unresolved detail | Current decision | Reason |
| --- | --- | --- |
| Prediction window and context | Compute prediction loss once for each of the five transitions in the extracted six-observation sequence. With history size 3, the successive context lengths are `[1, 2, 3, 3, 3]`; Two-Room uses history size 1, giving `[1, 1, 1, 1, 1]`. | Context grows from the sequence start, then slides at the configured history limit. The alternative would extract three overlapping four-observation windows and restart context in each, producing `[1, 2, 3]`, `[1, 2, 3]`, `[1, 2, 3]`. |
| LDAD residual stream and initialization | Width 192; queries initialized from Normal(0, 0.02); dropout 0; LeWM AdaLN-zero blocks; LayerNorm followed by a linear action output head. | Reuses the existing Transformer design. These details agree with [point-lewm](https://github.com/fafraob/point-lewm) code but are not established by the paper. Head dimension 64 does not determine the residual width. |
| Numerical action scaling | Z-scored executed actions for both LDAD targets and forward predictor inputs, using the same mean/std. | The paper does not establish numerical target normalization. This choice improved the paired Two-Room results at fixed λ=10; see [Ablations](#ablations). |
| Optimizer and schedule | AdamW, betas (0.9, 0.999), epsilon `1e-8`, weight decay `1e-3`; 1% linear warmup from zero followed by cosine decay to zero. | Inherits the LeWM training framework. The paper states the learning rate but does not disclose these choices. |
| Evaluation sampling and reporting | One seeded valid start per held-out trajectory; chosen run seeds 3072–3074. | Implements the trajectory protocol reproducibly. Exact author start states, seeds, and standard-deviation reporting convention are unavailable. |

The unofficial [point-lewm](https://github.com/fafraob/point-lewm) repository was consulted for additional clues. Its normalized LDAD targets agree with the current implementation; its five-frame predictor history differs. Its code is not treated as an official Delta-JEPA implementation or as evidence that missing author details have been resolved.

## Citation

If this implementation supports your research, cite the original Delta-JEPA and LeWorldModel papers.

```bibtex
@misc{zhang2026deltajepa,
  title         = {Delta-JEPA: Learning Action-Sensitive World Models via Latent Difference Decoding},
  author        = {Zhenghao Zhang and Yuanxiang Wang and Zhenyu Guan and Yujia Yang and Bingkang Shi and Tianyu Zong and Hongzhu Yi and Guoqing Chao and Xingchen Chen and Tiankun Yang and Chenxi Bao and Tao Yu and Jingjing Zhou and Jungang Xu},
  year          = {2026},
  eprint        = {2606.31232},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2606.31232}
}

@misc{maes2026leworldmodel,
  title         = {LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels},
  author        = {Lucas Maes and Quentin Le Lidec and Damien Scieur and Yann LeCun and Randall Balestriero},
  year          = {2026},
  eprint        = {2603.19312},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2603.19312}
}
```

## Ablations

### LDAD action-target normalization

The Delta-JEPA paper does not establish whether LDAD's executed-action targets are numerically normalized. The original implementation used unnormalized targets; the controlled experiment standardized them using the same saved action mean/std already used by the forward predictor. The unofficial [point-lewm](https://github.com/fafraob/point-lewm) implementation
provided a clue for this choice, rather than evidence of the authors' preprocessing.

Both variants were trained from scratch with seeds 3072–3074, identical saved splits and action statistics, and the same architecture, λ=10, optimizer, learning-rate schedule, batch size 128, and 50 training epochs. The control settings, 303 held-out episode IDs, starting steps, case seed, goal offset, and evaluation budget were also unchanged. Standardizing
LDAD targets changes the effective scaling of its reconstruction loss while retaining the configured loss weight.

| LDAD target scaling | Seed 3072 | Seed 3073 | Seed 3074 | Mean ± population SD |
| --- | --- | --- | --- | --- |
| Unnormalized | 79.54% | 88.45% | 86.14% | 84.71% ± 3.78 pp |
| Normalized (current implementation) | 87.13% | 91.09% | 88.12% | 88.78% ± 1.68 pp |

Normalization improved mean success by **4.07 percentage points**, with improvements on all three paired seeds. Values use 303 cases per seed and population standard deviation (`ddof=0`); means and differences are computed from unrounded rates. These results support using normalized targets in this implementation. They do not establish that the authors used this
preprocessing, and the 303-case evaluation remains distinct from the paper's 500-trajectory benchmark.

#### Original unnormalized-target results

The original campaign evaluated epoch-50 checkpoints on the same 303 held-out cases using the saved splits and statistics. Its per-seed counts are retained here:

| Training seed | Successful episodes | Failed episodes | Success rate |
| --- | --- | --- | --- |
| 3072 | 241 / 303 | 62 / 303 | 79.54% |
| 3073 | 268 / 303 | 35 / 303 | 88.45% |
| 3074 | 261 / 303 | 42 / 303 | 86.14% |

**Mean success rate: 84.71% ± 3.78 percentage points**, using population standard deviation across the three unrounded seed rates.

#### Original example episodes

The clips below are from the original unnormalized-target baseline: the first successful and first failed cases in seed 3072's recorded evaluation order. They illustrate outcomes. Both start at step `0`, with the recorded goal at step `100`. The previews show the final frame; video panels are agent, recorded dataset trajectory, and goal, from left to right. Click its MP4 link for the video.

| Successful episode | Failed episode |
| --- | --- |
| [![Successful Two-Room episode, final frame](assets/tworoom/seed-3072-env-0-success.png)](assets/tworoom/seed-3072-env-0-success.mp4) | [![Failed Two-Room episode, final frame](assets/tworoom/seed-3072-env-5-failure.png)](assets/tworoom/seed-3072-env-5-failure.mp4) |
| Seed 3072 · episode ID `780` · [Watch MP4](assets/tworoom/seed-3072-env-0-success.mp4) | Seed 3072 · episode ID `4525` · [Watch MP4](assets/tworoom/seed-3072-env-5-failure.mp4) |

### LDAD temporal horizon: five raw actions

**Why:** This controlled experiment tested whether LDAD would produce better planning representations when its five queries reconstruct **five raw environment actions spanning five environment steps**, instead of five frame-skipped action blocks spanning 25 environment steps. Both variants use normalized action targets.

The alternative uses the displacement between adjacent sampled observations, which are five environment steps apart. Each query reconstructs one two-dimensional Two-Room action, reducing the LDAD output head from ten values per query to two. The same six-observation batch supplies five adjacent endpoint pairs, covering the same 25 raw action targets as the five-block baseline. LDAD still receives only latent displacement, with mean-squared-error reduction and λ=10 unchanged.

All three models were trained from scratch for 50 epochs with seeds 3072–3074. Each reused its paired baseline's `training_data.npz` byte-for-byte, preserving the 9,450 / 50 / 500 train/validation/test splits and action statistics. Only LDAD's endpoint interval, target grouping and required output-head dimension changed.

| Training seed | Successful episodes | Failed episodes | Five raw actions | Five frame-skipped baseline |
| --- | --- | --- | --- | --- |
| 3072 | 113 / 303 | 190 / 303 | 37.29% | 87.13% |
| 3073 | 197 / 303 | 106 / 303 | 65.02% | 91.09% |
| 3074 | 217 / 303 | 86 / 303 | 71.62% | 88.12% |

**Mean success rate: 57.98% ± 14.87 percentage points**, compared with **88.78% ± 1.68** for the normalized five-block baseline. Means and population standard deviations use the three unrounded seed rates on 303 cases per seed.

This was an **unsuccessful ablation**: mean success fell by **30.80 percentage points**, with lower performance for every seed and substantially greater variation across seeds. The default remains five frame-skipped model steps spanning 25 environment steps; the five-raw-action alternative did not improve this reproduction. These results retain the reduced 303-case protocol and do not constitute the paper's 500-trajectory benchmark.
