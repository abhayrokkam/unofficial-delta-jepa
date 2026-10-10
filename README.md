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
[\hat a_t, \ldots, \hat a_{t+N-1}] = D_\Theta(\Delta z_{t,N}).
$$

**LDAD predicts the entire action sequence simultaneously.** Its non-causal Transformer processes $N$ learned action queries together, with the displacement injected through Adaptive Layer Normalization (AdaLN). Each query has an ordered output slot; an earlier predicted action is not fed back to generate the next one. The forward dynamics predictor remains causal and is used autoregressively for planning.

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
| Validation / test split | 50 / 500 whole trajectories | Delta-JEPA paper |
| Batch size | 128 | Inherited LeWM setting |
| Optimizer / weight decay | AdamW / `1e-3` | Inherited LeWM setting |
| LDAD horizon | 5 model steps | Delta-JEPA paper ($N=5$ learnable action queries) |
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

`training_data.npz` records train/validation/test episode ordinals, predictor action statistics, and the dataset name/path. Keep it alongside the model's `config.json` and weight files for evaluation. Training starts from scratch by default.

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

The `policy` path is relative to stable-worldmodel's checkpoint directory; an absolute path to the exported `.pt` file also works. Evaluation loads the saved action statistics and uses the saved held-out test trajectories. By default, it selects one valid start from each of 500 distinct test trajectories.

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

The epoch-50 checkpoints were evaluated on **303 distinct held-out test trajectories per seed**, using the original saved splits and action statistics. All three runs used identical train/validation/test splits (9,450 / 50 / 500 trajectories), the same ordered evaluation episodes, case seed `42`, and start step `0`. The selected episodes do not intersect the saved training split. Only 303 of the 500 reserved test trajectories support the 100-step goal offset; all 303 were evaluated, without replacement.

| Training seed | Successful episodes | Failed episodes | Success rate |
| --- | --- | --- | --- |
| 3072 | 241 / 303 | 62 / 303 | 79.54% |
| 3073 | 268 / 303 | 35 / 303 | 88.45% |
| 3074 | 261 / 303 | 42 / 303 | 86.14% |

**Mean success rate: 84.71% ± 3.78 percentage points.** The mean and population standard deviation (`ddof=0`) are computed across the three unrounded seed success rates. These are three model evaluations on the same 303 cases. The paper's exact seed values are not disclosed; 3072–3074 are chosen repository values.

Evaluation used CEM with 300 candidates, 30 elites, 10 iterations, a five-step model horizon, a 100-environment-step goal offset, and a 150-environment-step control budget. Each run loaded `weights_epoch_50.pt`. This is a **reduced-size held-out control evaluation**, not the paper's 500-trajectory benchmark.

#### Example episodes

The clips below are the first successful and first failed cases in seed 3072's recorded evaluation order. They illustrate outcomes. Both start at step `0`, with the recorded goal at step `100`. The previews show the final frame; video panels are agent, recorded dataset trajectory, and goal, from left to right. Click its MP4 link for the video.

| Successful episode | Failed episode |
| --- | --- |
| [![Successful Two-Room episode, final frame](assets/tworoom/seed-3072-env-0-success.png)](assets/tworoom/seed-3072-env-0-success.mp4) | [![Failed Two-Room episode, final frame](assets/tworoom/seed-3072-env-5-failure.png)](assets/tworoom/seed-3072-env-5-failure.mp4) |
| Seed 3072 · episode ID `780` · [Watch MP4](assets/tworoom/seed-3072-env-0-success.mp4) | Seed 3072 · episode ID `4525` · [Watch MP4](assets/tworoom/seed-3072-env-5-failure.mp4) |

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
| Meaning of `N=5` under frame skipping | Five sampled model steps across six observations. Each of five LDAD queries predicts a block of five raw actions. | Retains LeWM's action-block preprocessing. The paper does not establish whether N counts raw or frame-skipped steps. |
| Prediction window and context | Predict all five transitions with sliding task-specific LeWM history, using shorter initial contexts. | Six observations support LDAD while preserving the predictor context; its history is not enlarged to fit the endpoint interval. |
| LDAD residual stream and initialization | Width 192; queries initialized from Normal(0, 0.02); dropout 0; LeWM AdaLN-zero blocks; LayerNorm followed by a linear action output head. | Reuses the existing Transformer design. These details agree with [point-lewm](https://github.com/fafraob/point-lewm) code but are not established by the paper. Head dimension 64 does not determine the residual width. |
| Numerical action scaling | Unnormalized executed actions for LDAD; z-scored inputs for the forward predictor. | Follows a literal raw-action target while preserving LeWM predictor preprocessing. The paper contrasts raw actions with state-delta proxies without specifying numerical normalization [(point-lewm)](https://github.com/fafraob/point-lewm); this choice affects the effective action-loss scale. |
| Optimizer and schedule | AdamW, betas (0.9, 0.999), epsilon `1e-8`, weight decay `1e-3`; 1% linear warmup from zero followed by cosine decay to zero. | Inherits the LeWM training framework. The paper states the learning rate but does not disclose these choices. |
| Evaluation sampling and reporting | One seeded valid start per held-out trajectory; chosen run seeds 3072–3074. | Implements the trajectory protocol reproducibly. Exact author start states, seeds, and standard-deviation reporting convention are unavailable. |

The unofficial [point-lewm](https://github.com/fafraob/point-lewm) repository was consulted for additional clues. Its normalized LDAD targets and five-frame predictor history differ from the choices here. Its code is not treated as an official Delta-JEPA implementation or as evidence that missing author details have been resolved.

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
