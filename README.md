# LAD: Language-Conditioned Action Distillation for Steering Vision-Language-Action Models with Natural-Language Preferences

**Sudhanshu Agrawal, Arjun Gupte, and Joseph Tennyson** · Stanford University

This repository accompanies the [LAD paper](report/main.pdf). It includes the [LaTeX source](report/main.tex), demonstration generation, policy training, and evaluation code.

LAD teaches a robot to follow requests such as carrying an object quickly while keeping it close to the table. A frozen FPL teacher generates action chunks conditioned on numerical targets for speed, acceleration, and transport height. Given the same observations, the student learns to imitate those actions from the corresponding English requests.

On one LIBERO-PeRM chocolate-pudding pick-and-place task, LAD scores **41.15** in preference satisfaction and completes **94.23%** of episodes. The same teacher scores **14.21** when prompted directly in English and **58.30** with numerical targets. The evaluation covers 26 requests on ten held-out starting states per policy.

## Compute and access requirements

| What you want to run | Compute | Access you need |
|---|---|---|
| Recompute the paper’s evaluation metrics from the 1,040 bundled rollout records and build the manuscript | CPU laptop | The checkout and the dependencies in the quickstart below. No credentials, model downloads, or cloud account are required. |
| Train LAD for two updates and resume, or replay the full training run | Your own Linux CUDA host or cloud GPU (tested on an L40S) | The teacher, matching base weights, and teacher-action cache are public downloads. Use your own Hugging Face account with Google approval to download the PaliGemma tokenizer. Follow the [GPU walkthrough](#english-teacher-action-bc). |
| Run the published LAD policy in fresh simulator episodes | Your own CUDA GPU and simulator environment | Download the public LAD checkpoint and matching base, and use the same gated tokenizer. The teacher-action cache is only for training. See the evaluation section below. |

Keep your Hugging Face login on the host. The LAD Docker command mounts the downloaded files, so the training process can run without a token. Modal is optional. If you choose it, use your own workspace, credentials, storage, and GPU quota.

## 1. Quickstart: reproduce the evaluation on CPU

From this repository root, with Python 3.12:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements/report-lock.txt
python scripts/reproduce_results.py
python -m pytest -q tests
bash scripts/build_report.sh
```

The final command needs Tectonic (which fetches missing TeX packages) or a full TeX Live installation with `pdflatex`/`bibtex`. The official NeurIPS 2025 style is included with the `preprint` option.

No model, GPU, simulator rollout, API key, HF access, or Modal account is needed for this quickstart. Approximately 5.5 MB of immutable expert/evaluation metadata and saved states are included. Scoring rebuilds calibration from training expert rows, verifies input hashes and case identities, and scores 260 episodes for each model. It does not read trajectory images or load weights. On the tested Mac the numerical work takes seconds; initial Matplotlib font-cache setup may take longer. Allow a minute and under 1 GB RAM. Scoring writes to `results/` and `report/generated/`. The final build command writes `report/main.pdf`.

Primary outcome: **discrete success-gated satisfaction**. Continuous satisfaction is a secondary sanity check. Values below are mean ±1 standard error across ten initial-state averages (0–100; task failures contribute zero to satisfaction):

| Policy/interface | Successes | Task % | Discrete (primary) | Continuous (check) |
|---|---:|---:|---:|---:|
| Released LIBERO π₀.₅ + English | 260/260 | 100.00 ± 0.00 | 28.73 ± 0.82 | 50.39 ± 0.46 |
| Frozen FPL + English | 259/260 | 99.62 ± 0.38 | 14.21 ± 0.66 | 50.77 ± 0.35 |
| LAD (English) | 245/260 | 94.23 ± 1.43 | 41.15 ± 1.05 | 68.46 ± 1.21 |
| FPL numeric P5/P95 | 253/260 | 97.31 ± 0.82 | 58.30 ± 1.00 | 82.94 ± 0.72 |

`results/summary.csv` includes single, multi/nonconflicting, conflicting, and overall task/discrete/continuous scores, mean/min/max over queried axes, standard errors, and 95% Student-t intervals over state averages. `combinations.csv` contains every exact request. Each model's `scored.jsonl` retains raw metrics and per-axis scores. `dataset.json` reconstructs pair counts and label statistics. The overall rows of [the generated table](report/generated/overall.tex) reproduce the task-success and preference-satisfaction values in the paper’s overall evaluation table. The [group breakdown](report/generated/groups.tex) and [companion plot](report/generated/scores.pdf) give the means and standard errors behind the paper’s request-group figure. The exact Overleaf figure PDFs used to compile the paper are in [report/figures/](report/figures/). `reward_model.tex` renders the recorded reward-model table from its attributed training-run record; its accuracies are not independently recomputed without the external weights. `scripts/result_statistics.py` implements state aggregation, uncertainty, and paired tests. `state_metrics.csv` stores per-start metric averages; `uncertainty.json` records the SE convention; `paired_tests.csv`/`.json` contain all policy differences, t-statistics, degrees of freedom, raw/adjusted p-values, and difference intervals.


For each policy, first average the six single, ten nonconflicting multi, or ten conflicting requests within each initial state. Compute the sample standard deviation of the **ten state averages**, divided by √10. Tables and figure error bars use **±1 SE**, not 95% confidence intervals; exported 95% intervals use mean ± t(9, .975) × SE without clipping. Overall statistics similarly average the 26 requests within each state. The script checks matching evaluation cases before pairing policies.

Two-sided [paired t-tests](https://docs.scipy.org/doc/scipy-1.13.1/reference/generated/scipy.stats.ttest_rel.html) compare differences between matched state averages, with df=9. Holm correction covers the six policy pairs within each group and metric; significance uses adjusted p<.05. Tests for continuous and min/max scores are secondary. All-identical outcomes return p=1; nonzero constant differences are marked undefined. These are conditional, exploratory intervals over starts, not repeated-training-seed uncertainty. Zero observed SE does not establish zero population uncertainty.

The fixed experiment uses **one mission and one layout**, 20 saved expert starts (17 train / 2 validation / 1 test), and ten new evaluation starts. Each policy has one rollout per (start, request): **ten rollouts per request condition**, 260 per policy, 1,040 total. There are no repeated rollout seeds per case or independent trained-checkpoint replicates. Expert-generation master seed is 342; reward/numeric-BC training seed is 0; English-BC seed is 32903; eval-state seed is 9329; language sampling seed is 329; inference-noise master seed is 0 with deterministic per-start/chunk derivation. Saved wording is included because LLM calls are not guaranteed deterministic. Fresh reward-model and numerical-BC runs also apply the configured seed immediately before model construction. The archived checkpoints predate that initialization fix.

| Stage | Recorded GPU | Source |
|---|---|---|
| Axis reward model | One NVIDIA A10G | `fpl_training@2d7ca3a`, `docs/reward_model_training.md` |
| Numerical π₀.₅ LoRA fine-tuning | One NVIDIA H100 80 GB | Same revision, `docs/fpl_model_training.md` |
| English-BC distillation | One NVIDIA L40S | `arjun/vla-dpo@175c8cc`, `vla_dpo/distillation/overnight/cloud.py` |
| Four-policy evaluation | L40S, one per active profile | Bundled inference receipts and configuration |

## 2. Repository map

| Path | Purpose |
|---|---|
| `preference_pipeline/perm_pipeline/` | Generation, language, FPL/DPO exports, frozen eval set, batched inference, calibration/scoring |
| `preference_pipeline/configs/` | Mission grid, synonyms/system prompt, generation and evaluation settings |
| `src/reward_model/` | Axis-query FPL state reward model, pair dataset, Bradley–Terry training |
| `src/fpl_model/` | Scored dataset conversion, native numerical BC, checkpoint loader/preprocessing |
| `vla_dpo/distillation/overnight/` | Recorded English-BC teacher cache, training objective, EMA/resume |
| `vla_dpo/{dpo,train_dataset,openpi_pilot,trajectory_reader}.py` | Experimental flow-error DPO and OpenPI loader |
| `scripts/` | CPU reproduction, source setup, BC training, report build |
| `artifacts/` | Checksummed expert manifest, wording, frozen evaluation inputs and raw results |
| `third_party/` | Pinned LIBERO-PeRM submodule, MIT metric snapshot, upstream source receipt |
| `requirements/`, `docker/` | Separate pinned CPU, model-training, and simulator environments |
| `report/` | Final manuscript, bibliography, NeurIPS style and PDF. `figures/` holds the manuscript artwork and `generated/` holds the CPU analysis outputs. |

The complete simulator remains an upstream submodule. The six small metric files are an exact licensed snapshot for network-free CPU scoring; their hashes are checked against the same pinned upstream lock.

## 3. Data and generation

The analyzed dataset is [`329H/329`](https://huggingface.co/datasets/329H/329), revision `306a73e32ada6d92d5a942503a1479319337c0eb`, prefix `pudding_grid_329`. Access may require an authorized HF account. The saved config requested 30 starts with seed 342, but the frozen snapshot has **20 starts**, 16 full grids and four partial grids of 17 successful trajectories. It contains 1,092 episodes (900 train / 128 validation / 64 test) and 32,800 matched physical pairs. The manifest and resolved config are bundled in `artifacts/training/`.

For training, download the frozen snapshot:

```bash
hf auth login
hf download 329H/329 --repo-type dataset \
  --revision 306a73e32ada6d92d5a942503a1479319337c0eb \
  --include 'pudding_grid_329/*' --local-dir data
```

New generation requires the complete simulator and a separate Python 3.12 environment. `preference_pipeline/requirements-tested.txt` records the tested macOS generator environment; Linux inference uses `docker/requirements-sim-fpl.txt`. OMPL generation and platform OpenGL packages are not required for offline scoring.

```bash
git submodule update --init third_party/libero_perm
python3.12 -m venv .venv-sim
source .venv-sim/bin/activate
python -m pip install -r preference_pipeline/requirements-tested.txt
python -m pip install --no-deps -e preference_pipeline
cd preference_pipeline
python -m perm_pipeline generate --config configs/generation_smoke.yaml \
  --output outputs/new_smoke --num-starts 1 --workers 1 --seed 7331 --video
```

`generation_smoke.yaml` uses individual-axis sweeps. `generation.yaml` uses the full 64-cell grid; set `--num-starts 20 --seed 342` to create a new collection with the same sampling settings, **not a guarantee of recreating the partially saved historical snapshot**. Both default to local output, with HF publication disabled. Generation uses a saved scene/initial state across all conditions, deterministic derived seeds, two total attempts per condition, and saves only successful trajectories. Failed conditions remain in attempt statistics. Configuring `hf.repo_id` explicitly enables background batches of ten uploads; `keep_local` controls pruning after confirmed upload.

Per-run storage:

```text
config.json                         resolved experiment/mission settings
generation/trajectories.jsonl        one successful episode, hashes, levels, raw_metrics, HDF5 reference
generation/attempts.jsonl            attempts including failures
generation/stats.json                coverage and failures
trajectories/<mission>/<start>/      initial_state.npz and scene.xml
  <condition>/trajectory.hdf5        observations, actions, states, dones
  <condition>/video.mp4              only with --video
language/rewritten.jsonl             request pools and Nprompt
fpl/pairs.jsonl                      all physical pairs, monotonic per-axis labels
dpo/pairs.jsonl                      direction-conditioned rows and ties
```

Rewriting is a separate step; copy `preference_pipeline/.env.example` to `.env` and set `OPENAI_API_KEY` and `REWRITE_MODEL`. The recorded language model is `gpt-6-luna`; set `concurrency: 100` in the rewriting YAML to reproduce the generation concurrency. The system prompt and synonyms are saved in `artifacts/training/language/config.json` and the mission config. Use `--fake` to test the rewriting pipeline without an API key.

```bash
cd preference_pipeline
python -m perm_pipeline rewrite --root ../data/pudding_grid_329 \
  --config configs/rewriting_40.yaml --env-file .env
python -m perm_pipeline convert-fpl --root ../data/pudding_grid_329 --percentile-gap 10
python -m perm_pipeline convert-dpo --root ../data/pudding_grid_329 --all --percentile-gap 10
```

DPO uses the rewritten catalog by default (`--canonical` opts out); ties remain unless `--filter-ties` is passed. All three axes tie within `10/68*(P84-P16)` raw units. Labels are A wins=1, B wins=0, tie=.5. Each DPO row has `Nprompt`, requested directions/axes, per-axis labels and raw metrics, start/split, and trajectory A/B references. No physical pair crosses initial states. The opposite orientation uses a different compatible request. FPL has one row per physical pair with all three monotonic labels. The published tie thresholds were fitted across all exported expert episodes; this historical preprocessing includes held-out starts.

## 4. Model environments and training

The native training environment is `docker/Dockerfile.lean.fpl`, with PyTorch 2.6/CUDA 12.4 and the patched Transformers revision required by LeRobot 0.4.4. The Docker build and `requirements/training.txt` share the [Python package constraints](docker/constraints-native.txt) captured from the successful public-input LAD smoke image. OpenPI uses its own `uv.lock` at commit `215abfb217dbac7d5f1273282331b9b1866c0479`; never merge that environment with the native model environment. The MuJoCo simulator uses a separate environment (NumPy 1.26, robosuite 1.4, MuJoCo 3.3.1).

All commands below run from the repository root in the native environment, with this repository on `PYTHONPATH`. Build the native environment with `docker build -f docker/Dockerfile.lean.fpl -t cs329h-native docker`. Mount the repo at `/workspace` and data/checkpoints at `/data` when using Docker. Install source-specific editable packages only where documented; checkpoints retain their original base/tokenizer paths, so matching `/data` mount paths is the simplest way to reload them.

### Axis-conditioned reward training

The FPL source repository at the recorded commit contains no license file. The setup script fetches its exact `state_reward_model.py` into an ignored directory:

```bash
python scripts/setup_sources.py --fpl
python -m src.reward_model.train_reward_model \
  data.data_root=data/pudding_grid_329 data.start_ids=null \
  training.per_device_train_batch_size=256 \
  training.per_device_eval_batch_size=512 device=cuda precision=bf16 \
  wandb.mode=disabled
```

The dataset's frozen pair path is `fpl/ceb52dc4394c/pairs.jsonl` (the trainer default). For a newly exported dataset override `data.pairs_file=fpl/pairs.jsonl`. The trainer writes a unique run directory, split/provenance metadata, checkpoints, and `scores.json`. It trains a shared state transformer with a distinct learned axis query and head, uses Bradley–Terry soft labels including ties, and emits all three rewards. The recorded run used seed 0, 100 epochs, and about 22 minutes on one A10G. Training is not rerun during report reproduction.

### Numerical FPL behavior cloning

Use the reward run's `scores.json` to create the LeRobot database; this is CPU preprocessing, not another rollout:

```bash
python -m src.fpl_model.build_database \
  data.data_root=data/pudding_grid_329 data.scores_file="$RM_RUN/scores.json" \
  data.start_ids=null data.max_trajectories=null
python -m src.fpl_model.train_policy data.database_dir="$DATABASE" \
  model.base_checkpoint=/data/pi05_base \
  model.tokenizer_dir=/data/tokenizers/paligemma-3b-pt-224 \
  wandb.mode=disabled
```

Set `RM_RUN` and `DATABASE` to the directories printed by the previous commands. The CLI requires them rather than silently choosing a different model. Inputs are two images, joint/gripper state, and task plus all three rounded reward z-scores. The normalization, adapters, EMA weights and original base/tokenizer identity are saved. Seed 0; rank 16 language/rank 32 expert; horizon 16; effective batch 32; 11,010 updates; EMA .99. The recorded H100 training used 8.7 hours including initial data-loading overhead; the optimized implementation was approximately 1.3 seconds/update, about four hours for the core loop. Batch 16 without gradient checkpointing used roughly 64 GiB; smaller microbatches/gradient accumulation are needed on a 48 GB device.

### English teacher-action BC

The native GPU Dockerfile and its requirements are the original build inputs from `fpl_training@2d7ca3a`. Use them together for Arm A. The simulator has a separate environment. The native recipe pins the model stack and allows pip to resolve several utility packages, so a fresh build can differ from the cached training image.

**Download the published inputs.** On the host, run the commands below from the repository root with the Hugging Face CLI installed. The [teacher-action cache](https://huggingface.co/datasets/329H/lad-teacher-action-cache/tree/9d067b7a1a9db2f9d99f40de502a73c092734a87) contains 6,300 training observations (50,400 primary teacher action chunks), 48 validation observations, English prompt pools, and the frozen training schedule. Its 133 shards occupy 1.27 GB. The [πFPL teacher](https://huggingface.co/329H/pi-fpl/tree/5160262900fc06b19ab886a11965448cd98b4a02) and [πLAD student](https://huggingface.co/329H/pi-lad/tree/5c155bf018906f7be7d09d010117faaa4c5b54bb) share the same 14.47 GB [OpenPI base conversion](https://huggingface.co/329H/pi-fpl/tree/946dbe8a712fd8d265329ab437238d0afa323df5/base).

```bash
hf download 329H/lad-teacher-action-cache --repo-type dataset \
  --revision 9d067b7a1a9db2f9d99f40de502a73c092734a87 --local-dir data/lad-cache
hf download 329H/pi-fpl trainable_weights.safetensors fpl_policy.json fpl_train_stats.json \
  --revision 5160262900fc06b19ab886a11965448cd98b4a02 --local-dir data/pi-fpl
hf download 329H/pi-fpl --revision 946dbe8a712fd8d265329ab437238d0afa323df5 \
  --include 'base/*' --local-dir data/fpl-dependencies
```

The tokenizer is gated by Google. Request access on the [PaliGemma model page](https://huggingface.co/google/paligemma-3b-pt-224), sign in with the approved account using `hf auth login`, then download the recorded tokenizer revision:

```bash
hf download google/paligemma-3b-pt-224 tokenizer.json tokenizer.model tokenizer_config.json \
  special_tokens_map.json added_tokens.json --revision 35e4f46485b4d07967e7e9935bc3786aad50687c \
  --local-dir data/tokenizers/paligemma-3b-pt-224
```

Start the native environment on a Linux CUDA host with Docker GPU support. The bind mount places the base at the absolute path recorded in the teacher. Checkpoints and validation results persist in the host repository's `outputs/` directory.

```bash
docker build -f docker/Dockerfile.lean.fpl -t cs329h-native docker
docker run --rm -it --gpus all -w /workspace \
  -v "$PWD:/workspace" -v "$PWD/data/lad-cache:/data/lad-cache:ro" \
  -v "$PWD/data/pi-fpl:/data/pi-fpl:ro" -v "$PWD/data/tokenizers:/data/tokenizers:ro" \
  -v "$PWD/data/fpl-dependencies/base:/data/pi05_base:ro" \
  -e PYTHONPATH=/workspace:/workspace/vla_dpo \
  -e BC_CACHE=/data/lad-cache -e FPL_CHECKPOINT=/data/pi-fpl cs329h-native bash
```

Inside the container, use the following command for the full 12,600-update run, or skip directly to the two-update example below. Both read cached teacher actions and observations. The raw demonstration dataset is only needed for cache generation or the optional initialization parity check.

```bash
python scripts/train_english_bc.py \
  --cache-root "$BC_CACHE" --checkpoint "$FPL_CHECKPOINT" \
  --output outputs/english_bc --steps 12600 --microbatch 4
```

For a small-scale training run, use the same environment and inputs as above. The first command takes one optimizer step. The second resumes from that checkpoint and takes one more step.

```bash
python scripts/train_english_bc.py \
  --cache-root "$BC_CACHE" --checkpoint "$FPL_CHECKPOINT" \
  --output outputs/english_bc_smoke --steps 1 --save-every 1
python scripts/train_english_bc.py \
  --cache-root "$BC_CACHE" --checkpoint "$FPL_CHECKPOINT" \
  --output outputs/english_bc_smoke --steps 2 --save-every 1 \
  --resume outputs/english_bc_smoke/checkpoints/step-000001
```

Expect checkpoints for steps 0, 1, and 2 under `outputs/english_bc_smoke/checkpoints/` and held-out validation records under `outputs/english_bc_smoke/validation/`. This exercises training, saving, validation, and resuming. An L40S smoke test with no project volumes mounted downloaded the pinned cache, teacher, and base, loaded the gated tokenizer, and resumed from step 1. At steps 0, 1, and 2 it validated 24 held-out command comparisons per axis. The step-2 EMA SHA-256 was `8c29cae66ccde127a7d821748fe2fef033f2746d85c2ee81520bc71df78e43c3`, identical to the original submission smoke test on that hardware. The reported step-12,600 result can be reproduced separately from the bundled rollouts in the CPU quickstart.

The wrapper uses seed 32903, language-only LoRA, matched-noise teacher targets, and EMA. It saves step zero, steps 32/64/128, each epoch boundary, every 128 updates by default (adjust with `--save-every`), and the final step. Each save produces held-out teacher-action and command-flip metrics in `validation/step-*-ema.json`. Nonzero milestones also include raw-weight metrics. These are offline diagnostics. The simulator evaluation used for the paper is described below.

For the original step-zero parity and prompt-token checks on an L40S, use the bundled `parity.json` and `parity.npy`, set `PERM_TRAIN_ROOT` to the raw demonstrations, and add `--verify-init` to the training command. The regular cache-only replay still checks teacher-weight, normalization, and cache hashes. To rebuild the cache from the frozen design on a prepared GPU host, run `FPL_CHECKPOINT=... PERM_TRAIN_ROOT=... PYTHONPATH="$PWD:$PWD/vla_dpo" python -m distillation.overnight.cache "$BC_CACHE"`.

For a checkpoint produced by this submission trainer, use `--resume PATH_TO_STEP_DIRECTORY` and set `--steps` to the desired absolute update count. Source hashes are part of the optimizer-state receipt. To resume the **original overnight Arm A** use the [archived Arm A training source](https://github.com/jt701/329H/tree/efcfe40af89784c79b4d5b4a8b9b3926c7292024/vla_dpo/distillation/overnight) with the matching recorded environment. For **paper inference**, load the archived native EMA at `distill-overnight-1203-v1/A/checkpoints/step-012600`; this requires no optimizer state. Allow hours of GPU time for a full training replay.

**Archived Arm B experiment.** All reported LAD results use Arm A. Arm B added a loss every fourth update to match the teacher’s change in actions when one preference direction was flipped at the same observation. [Arm B training and comparison scripts](https://github.com/jt701/329H/tree/7305a9d8a450b2a69d094b1faf1e3425d69acd75/vla_dpo/distillation/overnight).

### Experimental DPO

`vla_dpo/dpo.py` defines the surrogate objective; `train_dataset.py` supplies streaming pair data, tie handling, a frozen OpenPI backbone and trainable action head. `openpi_pilot.py` reuses the pinned OpenPI loader. With that runtime on `PYTHONPATH`:

```bash
python vla_dpo/train_dataset.py check data/pudding_grid_329 \
  --manifest dpo/ceb52dc4394c/pairs.jsonl
python vla_dpo/train_dataset.py train data/pudding_grid_329 "$OPENPI_CHECKPOINT" outputs/dpo \
  --manifest dpo/ceb52dc4394c/pairs.jsonl --device cuda:0 --seed 42
```

Run `--help` for optimizer, chunk, beta, BC-regularization and resume controls. This experimental trainer is **not the native FPL/English-BC trainer** and is not the source of the four reported policy scores. Flow-error preference loss is a surrogate for action likelihood. A matched DPO-vs-BC experiment remains future work.

**Controlled carry-speed diagnostic.** This earlier CPU experiment used OpenPI `pi05_base` with only `action_out_proj` trainable. The two prompts (“Move quickly” and “Move slowly”) reverse which of the same two 10-action carry windows is preferred. Adam fit one shared noise draw at flow time 0.5 for 2,048 updates. The 16 fresh draws reuse the same windows and wording. They test sensitivity to flow noise and time, and provide no closed-loop or language-generalization score.

Download the two recorded trajectories from the pinned diagnostic revision of the public dataset. This revision lives on the separate `dpo-carry-replay` branch.

```bash
hf download 329H/329 --repo-type dataset \
  --revision 4bef5acf1281486d50dc449ebaee24498103622c \
  --include 'diagnostics/carry-speed/**' --local-dir data
export PUDDING_TOY="$PWD/data/diagnostics/carry-speed"
```

To replay, use the OpenPI Python environment with MLflow installed. Set `OPENPI_CHECKPOINT` to the converted PyTorch `pi05_base` directory containing its `source.json` and LIBERO normalization assets. The [original setup notes](https://github.com/jt701/329H/blob/175c8cc/vla_dpo/README.md) describe checkpoint preparation. Run both commands from the repository root using the same MLflow store. For the second command, set `ADAM_RUN_ID` to the run ID printed for **Adam, decay 0** by the first.

```bash
export MLFLOW_TRACKING_URI="file://$(pwd)/outputs/carry-diagnostic-mlruns"
python vla_dpo/compare_head_optimizers.py "$PUDDING_TOY" "$OPENPI_CHECKPOINT"
python vla_dpo/compare_flow_regularization.py "$PUDDING_TOY" "$OPENPI_CHECKPOINT" \
  --baseline-id "$ADAM_RUN_ID"
```

In the archived Adam run, training-draw DPO loss fell from 0.693 to 0.139 while preferred and rejected flow MSE rose from 0.256 and 0.259 to 537.29 and 556.37. Adding preferred-chunk flow loss with weight 0.1 reduced preferred MSE to 0.028 on the fitted draw. Both prompt directions had positive reference-relative margins on 3/16 fresh draws at that weight, versus 6/16 with DPO alone.

## 5. Evaluation: fixed inputs → inference → offline scoring

The exact 260-case panel is `artifacts/evaluation/set/`. Its 10 starts (seed 9329) each have 26 requests; images/trajectories are not needed to specify cases. `manifest.jsonl` stores `eval_id`, mission/start, `Nprompt`, requested `{axis,direction}` pairs, and scene/state paths and hashes. Newly generated panels can be made with `python -m perm_pipeline eval-set --help`; the default reuses the training rewrite system prompt but queries new wording. Fresh wording does not guarantee semantic correctness or non-overlap.

`evaluation_rollout.py` restores a start, validates it, runs a policy, and saves success, raw metrics, model conditioning, timing, trajectory references and reset provenance. Failures are retained in evaluation, unlike successful-only expert generation. Independent fresh simulator processes share a batching policy server. Recorded runs used 8 workers/max-batch 8, seed 0, 600 actions max, native FPL action slots `[1:9]`, baseline slots `[0:5]`, and ten flow steps. Reset errors retry twice then abort; ordinary task failures are saved. Legacy input sets without settled numeric vectors record hash mismatch warnings; new sets compare numeric settled states with configurable tolerance.

The four evaluation profiles use three checkpoint downloads. Both FPL profiles use the [published teacher](https://huggingface.co/329H/pi-fpl/tree/5160262900fc06b19ab886a11965448cd98b4a02). To obtain the evaluated English student and the standalone LIBERO baseline:

```bash
hf download 329H/pi-lad --revision 5c155bf018906f7be7d09d010117faaa4c5b54bb --local-dir data/pi-lad
hf download 329H/pi-0.5-libero --revision 86c67b5dcefa52037577a3e15dde5225c9c86441 --local-dir data/pi05_libero
```

The [English student](https://huggingface.co/329H/pi-lad/tree/5c155bf018906f7be7d09d010117faaa4c5b54bb) is Arm A step 12,600. It uses the same base and tokenizer mounts as the teacher. The [LIBERO baseline](https://huggingface.co/329H/pi-0.5-libero/tree/86c67b5dcefa52037577a3e15dde5225c9c86441) mirrors `Fisher-Wang/pi05-libero-pytorch@ab107fbe6661e8abfec0f13dc27bfd3fafe24c69`. For fresh inference on another host, point the checkpoint fields in `preference_pipeline/configs/evaluation_inference.yaml` to the downloaded directories. The checked-in paths describe the original Modal volumes. The numeric FPL profile reads the bundled [training reward scores](artifacts/evaluation/fpl-numeric-p05p95/fpl_scores.json) to compute the 5th and 95th percentiles for each axis from the training split. The launcher includes this file in the Modal environment. Both local and Modal runs verify its SHA-256 before use. The original inference receipts are in `artifacts/evaluation/*/config.json`.

To run inference on Modal in your own workspace, first stage the inputs for your selected profiles in your own volumes. Set the volume names and checkpoint paths in `preference_pipeline/configs/evaluation_inference.yaml` to match. The names in the checked-in example refer to the historical run. Then launch from the repository root:

```bash
bash preference_pipeline/prepare_eval_inference.sh
cd preference_pipeline
MODAL_ENVIRONMENT=main PERM_EVAL_GPU=L40S python -m modal run --detach modal_eval.py \
  --eval-local ../artifacts/evaluation/set --output submission_new_run \
  --workers 8 --max-batch 8 --score-after
```

Inference uses the sources in this checkout. Configure H100 with `PERM_EVAL_GPU=H100`; profiles run sequentially unless `--parallel-models` is explicit (one GPU per profile). Modal is optional: `python -m perm_pipeline eval-inference --help` runs the same server/simulator orchestration on another prepared host. Use a fresh output name. Checkpoints/data volumes are read-only; results go to `329H-eval-results`. Inference timing includes CPU simulation/rendering and server batching, not just GPU compute. The saved numeric run spent about 36 minutes inside model inference; total wall time also includes startup, resets and I/O.

### Shared-axis scoring

Only raw **expert** metrics determine anchors. Use each axis's low/high cells while holding other axes at their mission baseline. Take a median per start and then the median across available training starts. The same axis endpoints apply in every request; lower requests swap them. Current raw low/high anchors:

| Axis | Low endpoint | High endpoint | Units |
|---|---:|---:|---|
| speed | 212 | 158 | steps to success |
| acceleration | .0011382722 | .0030745660 | m/step² |
| height | .2528276014 | .4385223187 | m |

Continuous satisfaction is `100*clip((raw-reference)/(target-reference),0,1)`, not an empirical rank. Discrete scores are 0 below 50, .25 at 50–75, .5 at 75–95, and 1 at ≥95. Only queried axes contribute. Average the per-episode mean/min/max across **all** episodes, with task failures contributing zero. The code can still read historical conditional calibration, but the default config and report use only `single_axis`.

```bash
export PYTHONPATH="$PWD/preference_pipeline:$PWD"
python -m perm_pipeline eval-score calibrate \
  --train-root artifacts/training --root artifacts/evaluation/set \
  --config preference_pipeline/configs/evaluation_scoring.yaml \
  --anchor-mode single_axis --output results/calibration.json
python -m perm_pipeline eval-score score \
  --root artifacts/evaluation/set --rollouts artifacts/evaluation/fpl-numeric-p05p95 \
  --calibration results/calibration.json \
  --config preference_pipeline/configs/evaluation_scoring.yaml \
  --continuous-scoring --output results/numeric_continuous
```

The direct scorer needs the simulator submodule or `LIBERO_PERM_ROOT="$PWD/third_party/metric_snapshot"`. Use `--no-continuous-scoring` and another output directory for discrete results. `scripts/reproduce_results.py` performs both for all four modes automatically. P5/P95 numerical policy targets (−1.8/+1.6, −1.3/+2.1, −1.3/+1.4) are learned-reward z-scores and completely separate from these physical evaluation anchors.

## 6. Testing, provenance and limitations

`python -m pytest -q tests` is the light CPU quickstart check. The larger pipeline suite uses simulator/LLM dependencies but mocks generation and API calls; it also tests local IPC with synthetic clients, requiring permission to bind localhost. DPO unit tests use tiny CPU tensors, not policy weights:

```bash
CUDA_VISIBLE_DEVICES='' PYTHONPATH="$PWD/preference_pipeline:$PWD/vla_dpo:$PWD" \
  LIBERO_PERM_ROOT="$PWD/third_party/metric_snapshot" \
  python -m pytest -q preference_pipeline/tests vla_dpo/test_dpo.py vla_dpo/test_train_dataset.py tests
```

For DPO data tests install `requirements/tests-extra.txt` with `-c requirements/report-lock.txt` in addition to CPU PyTorch; the production OpenPI runtime already pins JAX. Native-model tests under `src/*/tests` require their respective LeRobot/Transformers environments. No training or full model import is part of the report quickstart. Local tests cover data, scoring, scheduling, inputs and output schemas; they do not validate GPU image builds or full retraining. The original CPU audit is recorded in `artifacts/validation.json`. The public-input GPU smoke test is documented under [English teacher-action BC](#english-teacher-action-bc).

Scientific limits: one task/layout, 20 training-pool starts with partial coverage, 10 eval starts, synthetic metric labels, one saved seed/wording per case, transductive historical tie/z-score preprocessing, teacher/student command coverage mismatch, and legacy settled-state hashes (234/260 matched cases have the same actual settled hash across all four policies). DPO was an exploratory experiment. All four reported policy scores come from the shared simulator evaluation.

## 7. Attribution and licenses

Original project code: Sudhanshu Agrawal, Arjun Gupte, Joseph Tennyson; see `LICENSE`. Combined sources derive from `fpl_training@2d7ca3a` (reward/numeric BC) and `arjun/vla-dpo@175c8cc` (English BC/OpenPI/DPO), plus `codex/eval_inference@ddda7a5` and its saved uncommitted evaluation improvements. The BC wrapper separates training from simulator evaluation while preserving the original loss, sampling, and EMA implementation.

LIBERO-PeRM is pinned at `712c808`; its MIT license is kept in the submodule and exact metric snapshot. FPL is pinned at `dfb62a8`; its source is fetched on demand because no license is declared at that revision. OpenPI is Apache-2.0, LeRobot Apache-2.0, Transformers Apache-2.0, and MuJoCo Apache-2.0; installed distributions retain their notices. External weights, tokenizer access terms, and datasets remain governed by their owners. `third_party/sources.json` records sources/hashes. No external code is relicensed under the project's license. NeurIPS style attribution is preserved verbatim.
