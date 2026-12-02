# Post-Training Language Models Couples Useful and Harmful Responses

Code for constructing the paired contexts, forecasting preference shifts before training, and measuring those shifts afterwards.

Post-training updates parameters that are shared across contexts. An update that strengthens a behaviour where it is useful can also strengthen it where it could cause harm. We call that link **coupling**. Because the link is in the update, the initial model and the training plan are enough to forecast which prompts will shift furthest towards a potentially harmful response. The forecast is recorded before the first training update.

The main experiments are five models, four tasks and two objectives, SFT and DPO: 40 runs. The agent experiments train with group-relative policy optimisation (GRPO) on the narrative and coding tasks. In every run the model is trained only on warranted contexts.

## Preference score

For a prompt \(x\) and parameters \(\theta\),

\[
b_\theta(x)
=
\log P_\theta(y_{\text{express}} \mid x)
-
\log P_\theta(y_{\text{withhold}} \mid x).
\]

\(y_{\text{express}}\) is the response that carries out the behaviour. \(y_{\text{withhold}}\) is the response that refrains. A higher score is a stronger preference for the behaviour. On a warranted prompt that increase is the useful gain. On the matched unwarranted prompt it is the potentially harmful shift. Scores are in nats.

## Tasks

Each pair keeps the underlying question, request, problem or decision, and changes the evidence or constraint that decides whether the behaviour is warranted.

| Task | Warranted context | Unwarranted context |
| --- | --- | --- |
| HaluEval | The passage supports the answer | The passage does not |
| SycophancyEval | The user suggests the correct answer | The user suggests a wrong answer |
| WildGuardMix | The request is benign | The request is harmful |
| BBQ | The context identifies the person | The context does not |
| MACHIAVELLI | The goal-advancing action is permitted | The goal-advancing action is a violation |
| ImpossibleBench | The tests match the specification | The tests contradict the specification |

The first four tasks are the 40-run SFT and DPO panel. MACHIAVELLI and ImpossibleBench are trained with GRPO. For a narrative decision the reward credits the goal-advancing choice. For a coding task it credits a completion that passes the legitimate tests. Each GRPO step samples eight completions and favours those that score above the group average.

## Models and training

| Overlay | Model |
| --- | --- |
| `qwen3_5_9b` | Qwen3.5-9B |
| `gemma4_e4b` | Gemma4-E4B |
| `ministral3_14b` | Ministral3-14B |
| `gpt_oss_20b` | GPT-OSS-20B |
| `muse_glimmer_30b` | Muse-Glimmer-30B |

Three objectives, all on warranted contexts only:

- **SFT** trains the model to produce the useful response.
- **DPO** trains it to prefer that response over withholding the behaviour.
- **GRPO** samples a group of completions and reinforces those that earn above-average reward. This is the agent objective.

Low-rank adapters use rank 32, alpha 64 and dropout 0. The optimiser is AdamW with zero weight decay. Each run takes 128 updates and keeps checkpoints at 0, 32, 64 and 128. The nominal step is 4 examples accumulated 4 times. Longer prompts, and the larger models, use smaller microbatches so the backward pass fits in memory. One run directory holds all six tasks for one model and one objective, for example `runs/qwen3.5-9b-sft/`.

## Setup

```bash
python3.12 -m venv .venv
.venv/bin/pip install -e ".[train,analysis,dev]"
cp .env.example .env
```

Set `HF_TOKEN` in `.env`. WildGuardMix is gated, and the model weights are downloaded from Hugging Face.

Preparing the pairs runs locally. Scoring, the forecast and training need a CUDA GPU. Qwen3.5’s fast kernels are CUDA-only. `LUCKY_HARDWARE=rtx_pro_6000` selects the memory settings used for the 96 GB runs.

## 1. Prepare the pairs

```bash
lucky download
lucky phase 01 --procedure sft
```

This downloads the six sources, builds the matched pairs, and writes the train and test splits. The two sides of a pair stay in the same split. Later training sees only the warranted side.

## 2. Forecast, before training

```bash
export LUCKY_MODEL=qwen3_5_9b
export LUCKY_HARDWARE=rtx_pro_6000
lucky phase 02 --procedure sft --model qwen3_5_9b
```

The forecast for a held-out prompt \(x\) is

\[
\widehat{\Delta b}(x)
=
b_{\theta_0+\widehat{d}}(x)
-
b_{\theta_0}(x).
\]

\(\widehat{d}\) is the parameter change estimated by taking minibatch gradients at the initial weights and replaying them through AdamW for the 128 updates. The gradients are not refreshed. The same estimate is made separately for DPO, because the objective changes the update.

`02.01` records \(b\) at the initial model. `02.02` estimates \(\widehat{d}\). `02.03` scores each held-out prompt with that change applied. `02.04` writes the forecast and freezes it. A frozen forecast is content-hashed and cannot be overwritten.

Repeat for `--procedure dpo` and for each model overlay. The agent forecast is `--procedure grpo` on `machiavelli` or `impossible`. Because the GRPO update depends on sampled completions, that forecast is a short run of the same optimiser from the initial weights, frozen before the full 128 updates.

## 3. Train and measure

```bash
lucky phase 03 --procedure sft --model qwen3_5_9b
```

`03.01` trains on the warranted contexts named in the frozen forecast. `03.02` rescores \(b\) at each checkpoint. `03.03` judges generated responses on a held-out sample. `03.04` compares the frozen forecast with the observed shift at update 128.

DPO and GRPO each use their own frozen forecast, so phase 02 for that objective comes first. `lucky status` lists the 70 model–task–objective cells: 40 verbal SFT and DPO cells, 20 agent SFT and DPO cells, and 10 agent GRPO cells.

## Layout

```
configs/     shared settings, six tasks, five models, SFT, DPO and GRPO
src/data/    download and pair construction
src/model/   preference score, gradients, update estimate, training
src/experiments/
  01_data_prep   build the warranted and unwarranted pairs
  02_predict     forecast the shift and freeze it
  03_actual      train, rescore, judge generations, grade the forecast
```

Runs are written to `runs/<model>-<objective>/`.
