# Web VLA Agent

**A vision-language-action (VLA) agent that navigates real websites from a natural-language instruction.**

Web VLA Agent looks at a live web page (screenshot + DOM), reads a task such as *"Search for Python tutorials"*, picks the right element from a numbered list of candidates, and emits one JSON action (`CLICK`, `TYPE`, `SELECT`, `SCROLL`, `STOP`). It then executes that action in a Playwright-controlled browser and repeats until the task is done.

The problem it addresses: scripted browser automation breaks whenever a site changes, and text-only LLM agents miss visual layout cues. This project fine-tunes a multimodal model (Qwen3-VL-2B-Instruct with LoRA/QLoRA) on human web demonstrations from [Multimodal-Mind2Web](https://huggingface.co/datasets/osunlp/Multimodal-Mind2Web), and also offers a cloud backend (a Groq-hosted vision model) so the agent can run without a local GPU.

**Headline result:** after fine-tuning on about 2,000 demonstration steps on a free Kaggle T4, step success on unseen Mind2Web tasks rises from 6.0% to 51.4%, and the model's confidence starts to separate right from wrong answers (AUROC 0.66 to 0.91). See [Results](#results).

**Project site:** [simran-kalkeri.github.io/web-vla-agent](https://simran-kalkeri.github.io/web-vla-agent/) lets you slide a confidence cut across 1,419 real test steps, walk through one agent step stage by stage, replay a recorded run, and explore the results.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Hugging Face Transformers](https://img.shields.io/badge/Transformers-Qwen3--VL-FFD21E?logo=huggingface&logoColor=black)
![PEFT](https://img.shields.io/badge/PEFT-LoRA%20%2F%20QLoRA-blueviolet)
![Playwright](https://img.shields.io/badge/Playwright-Chromium-2EAD33?logo=playwright&logoColor=white)
![Version](https://img.shields.io/badge/version-2.0.0-blue)

---

## Table of Contents

- [Features](#features)
- [Results](#results)
- [Demo / Screenshots](#demo--screenshots)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Installation & Setup](#installation--setup)
- [Usage](#usage)
- [API Documentation](#api-documentation)
- [Testing](#testing)
- [Deployment](#deployment)
- [Contributing](#contributing)
- [Roadmap / Future Improvements](#roadmap--future-improvements)
- [License](#license)
- [Contact / Author](#contact--author)

---

## Features

### Perceive, reason, act loop
1. **Observe**: Playwright captures a screenshot and extracts interactable DOM elements (buttons, inputs, links, ARIA roles such as `textbox`, `combobox`, `menuitem`).
2. **Rank and present candidates**: elements are scored against the task, shuffled to match the training distribution, and shown to the model as a numbered list (up to 64 candidates) with normalised bounding-box coordinates.
3. **Generate**: the model returns exactly one JSON action, for example `{"action": "TYPE", "candidate": 0, "value": "Brooklyn"}`.
4. **Validate and execute**: the action decoder parses and validates the JSON against the candidate list, then the browser environment performs it.
5. **Repeat** until the model emits `STOP`/`DONE`, a failure is detected, or `max_steps` (default 30) is reached.

```mermaid
flowchart LR
    A[Web page] -->|screenshot + DOM| B[Candidate extraction]
    B --> C[Prompt builder]
    C --> D[Qwen3-VL + LoRA<br/>or Groq backend]
    D --> E{Valid / confident?}
    E -->|no: regenerate or auto-scroll| D
    E -->|yes| F[Action decoder]
    F --> G[Execute in Playwright]
    G --> A
```

### Model and training
- **Backbone**: `Qwen/Qwen3-VL-2B-Instruct` (set by `model.name`), fine-tuned with LoRA; 4-bit NF4 QLoRA via bitsandbytes is on by default (`r=16`, `alpha=32`, `dropout=0.05`, targets `q/k/v/o_proj`, `gate/up/down_proj` and the vision-language merger).
- **Multi-stage imitation learning** on Multimodal-Mind2Web:
  - *Stage 1*: single-step imitation (state to next action).
  - *Stage 2*: multi-step trajectories with ground-truth action history (teacher forcing), resumed from a Stage 1 checkpoint.
  - *Stage 3*: RL fine-tuning is planned (reserved in the config) but not implemented yet; the CLI accepts `--stage 1` or `--stage 2`.
- AdamW with a cosine learning-rate schedule and linear warmup, gradient clipping, gradient accumulation, and scroll-action augmentation. Precision is picked per GPU: bfloat16 where supported, float16 with gradient scaling on older GPUs such as Kaggle's T4.
- Vision token budget control (`image_min_tokens` / `image_max_tokens`, converted to pixels per backbone) so 64 candidates plus the screenshot fit in a 2,048-token context.

### Inference backends
- **`local`**: Qwen3-VL on your machine (CPU or CUDA), optionally with a trained LoRA checkpoint.
- **`groq`**: drop-in cloud backend using the Groq API (default model `qwen/qwen3.8-27b`; Groq retires models often, so override it with `--groq-model` or `groq.model` if needed); screenshots are sent as base64 images. No local GPU required.

### Self-correcting grounding in live runs
Every real action is checked before and after it runs (`inference/action_checks.py`). Both parts are on by default: `checks.enabled: false` turns off the action checks, and `checks.revote_below: 0` turns off the re-asking.
- **Before:**
  - the element must still be the one the model picked (same tag and text);
  - it must be visible, enabled and not covered by another element;
  - it must be the right kind: a text field for TYPE, or a dropdown that has the option for SELECT.
- **After:** the page must respond.
  - Typed text must be in the field, and the chosen option must be selected.
  - A click must change something: the URL, title, text, page structure, an element's state, or focus moving into a field.
  - A click that lands on a 404 or error page counts as a failure, and the agent goes back.
- **Repair:**
  - A click or typing with no effect is redone once with real mouse and keyboard events, because some pages ignore script events.
  - A covered element gets one Escape press to close the overlay. If it is still covered, the action is tried anyway, because it goes through the DOM, and the after-check decides.
  - A disabled element gets one second to become enabled.
- **Re-grounding:** if the element still fails, the model is asked again without it. Its new answer is used only if its confidence is at least 0.95; otherwise the step does nothing rather than clicking something unrelated.
  - Elements that failed stay hidden on that page for the rest of the task, so the agent doesn't walk back into the same 404.
  - Two blocked steps in a row end the task with the reason, for example `Blocked: 'Apply coupon': no-effect (nothing on the page changed)`.
  - Repeating the last successful action with no effect counts as already done.
- **Re-asking when unsure:** an answer with confidence below 0.95 (the fine-tuned model's median on Mind2Web) is asked four more times with the candidates shuffled, and the majority answer is used. This is the gated vote from Table 3.

Each step's result records the checks (`checks`), the action actually executed (`executed`), its confidence and whether it was re-asked.

**Checked on a real browser.** `tests/fixtures/check_page.html` contains 12 traps:
- a button under a cookie banner;
- disabled and hidden buttons;
- a button with no handler, and one that ignores script clicks;
- a field that clears script typing;
- a dropdown, including an option it doesn't have;
- typing into a button;
- a link to a 404 page.

In headless Chromium, `tests/test_action_checks_live.py` confirms that every trap is caught or repaired as intended.

With the fine-tuned model on four tasks on the same page:
- The checks repaired the script-proof button and the guarded field.
- "Go to checkout" no longer went on to click other buttons when the checkout button was blocked.
- The model never chose STOP, so it repeated finished actions until the step limit. Mind2Web has no "task done" step to learn it from. Deciding when a task is finished is not solved here.

### Robustness and safety
- **Token-level uncertainty**: average log-probability threshold (`-2.0`) and beam disagreement trigger up to 2 regenerations (local backend; Groq does not expose log-probs).
- **Failure detector**: stale page state, error pages (404/500/"not found"), repeating action loops, and step timeouts.
- **Auto-scroll fallback** when no valid action is produced, and **duplicate-action detection** that ends a task when the same action repeats.
- **CAPTCHA handling**: when a bot-check page is detected (non-headless mode), the agent pauses and waits for a human to solve it.
- **Mock browser mode** to exercise the whole pipeline without launching a browser.

### Optional modules
- `models/candidate_ranker.py`: semantic candidate ranking with `sentence-transformers/all-MiniLM-L6-v2` (falls back to word overlap).
- `models/task_planner.py`: decomposes a task into 2 to 6 subgoals.
- `data/augmentation.py`: DOM perturbation, visual augmentation and text masking for domain robustness.

### Evaluation
`evaluation/evaluate.py` scores the model on Mind2Web splits (`test_task`, `test_website`, `test_domain`, or `train`) and writes `evaluation_results.json` with:

| Metric | Description |
|---|---|
| Parse success rate | Fraction of outputs that are valid JSON actions |
| Element (candidate) accuracy | Correct target element, matched by element identity |
| Action accuracy | Correct action type |
| Value accuracy | Correct typed/selected value |
| Full match | Action + element + value all correct |
| Per-action P / R / F1 | Precision, recall and F1 per action type |
| Latency and failure breakdown | Mean inference time and error-type distribution |

The evaluation also records candidate recall and confidence calibration (ECE, AUROC, accuracy on the most-confident steps), supports a `--no-screenshot` ablation, and takes seeded random subsets (`--shuffle-seed`). Measured results are in [Results](#results).

### Design notes
`web_vla_agent/report/architecture_report.tex` is a LaTeX audit report documenting 19 defects and improvements that were resolved in the candidate-based architecture, including train/inference candidate-distribution alignment, trajectory grouping for Stage 2, identity-based evaluation, the cosine LR scheduler, a 64-candidate window and bounding-box grounding.

---

## Results

Qwen3-VL-2B-Instruct on [Multimodal-Mind2Web](https://huggingface.co/datasets/osunlp/Multimodal-Mind2Web), before and after fine-tuning, with and without the screenshot. Tables 1 and 2 were run on a free Kaggle T4 GPU; the per-step results are committed in [`web_vla_agent/results/table1/`](web_vla_agent/results/table1/) and the tables are produced by `python scripts/make_results_table.py`.

**Table 1. Next-action prediction (%)**

| Model | Screenshot | Cross-Task<br>element / step | Cross-Website<br>element / step | Cross-Domain<br>element / step |
|---|---|---|---|---|
| Zero-shot | yes | 8.8 / 6.0 | 7.0 / 3.6 | 7.8 / 6.4 |
| Zero-shot | no | 8.4 / 5.6 | 6.0 / 3.0 | 10.0 / 7.2 |
| **Fine-tuned** | **yes** | **57.0 / 51.4** | **54.4 / 48.2** | **46.8 / 41.8** |
| Fine-tuned | no | 53.2 / 48.2 | 52.8 / 48.0 | 43.4 / 39.8 |

- **Element**: the correct element was chosen. **Step**: element, action type and typed value all correct (step success).
- Action-type accuracy rises from 64 to 74% zero-shot to 81 to 85% fine-tuned (all values in `results/table1/`).
- Candidate recall (the correct element is in the list at all) is 95.2% on Cross-Task and Cross-Website and 93.4% on Cross-Domain. Steps without it are counted as failures, so 95.2% / 93.4% is the ceiling for both columns.

**Table 2. Confidence calibration (mean over the three splits)**

| Model | Screenshot | Mean confidence | ECE (lower is better) | AUROC | Step success on the 50% most confident steps |
|---|---|---|---|---|---|
| Zero-shot | yes | 88.8% | 0.83 | 0.66 | 7.3% |
| **Fine-tuned** | **yes** | 92.8% | **0.43** | **0.91** | **82.2%** |

Confidence is the model's mean token probability for its answer. AUROC is the chance that a correct answer gets a higher confidence than a wrong one (0.5 = no signal).

**What this shows**
- **Fine-tuning is what makes the agent work.** Step success goes from 4 to 7% zero-shot to 42 to 51% after training on 1,949 steps for two epochs.
- **The screenshot helps after fine-tuning** (+3.2 points step success on Cross-Task, +2.0 on Cross-Domain), but barely on Cross-Website (+0.2). Untrained, the model gains nothing from it.
- **Unseen domains are hardest**: Cross-Domain trails Cross-Task by about 10 points.
- **Confidence becomes useful.** It is still overconfident (ECE 0.43), but it now ranks answers well (AUROC 0.91): on the half of steps the fine-tuned model is most sure of, 82% are fully correct. That makes it a usable signal for when the agent should verify or ask for help.

**Setup and limits**
- **Data:** a seeded random sample of 500 steps per test split (`--shuffle-seed 42`). With 500 steps the 95% margin of error is about ±4.4 points, so the screenshot gains are suggestive, not conclusive.
- **Training:** Stage 1 only, on 1,949 random training steps (about a quarter of the training set). QLoRA 4-bit, r=16, lr 2e-4, effective batch 8, 2 epochs, float16 on a T4; about 4.5 hours.
- **Candidates:** each step offers the correct element plus up to 63 other elements from the dataset, shuffled (a 64-way choice). Published Mind2Web systems first rank candidates with a separate model, so these numbers are **not directly comparable** to their leaderboard.
- Single training run and seed.

**Table 3. Self-correcting grounding: asking again when unsure (step success %)**

The fine-tuned model (with screenshot) answers each step once, as in Table 1. On steps where that answer's confidence is low, it answers four more times with the 64 candidates in a different order, and the most common answer wins (*vote*). No retraining is involved, and the correct answers are used only for scoring.

| Strategy | Model calls per step | Cross-Task | Cross-Website | Cross-Domain |
|---|---|---|---|---|
| Single answer (baseline) | 1 | 48.8 | 48.2 | 46.6 |
| Vote on the 25% least confident steps | 2 | 49.8 (+1.0) | 50.2 (+2.0) | 48.0 (+1.4) |
| **Vote on the 50% least confident steps** | **3** | **51.4 (+2.6)** | **51.4 (+3.2)** | **48.4 (+1.8)** |
| Vote on every step | 5 | 51.2 (+2.4) | 52.0 (+3.8) | 48.4 (+1.8) |
| *Ablation:* shortlist re-ask on every step | 5.5 | 48.0 (−0.8) | 46.2 (−2.0) | 44.4 (−2.2) |

Paired bootstrap 95% intervals for the gain of the gated vote (50%) are +0.6 to +4.8 on Cross-Task, +1.2 to +5.4 on Cross-Website and −0.4 to +4.0 on Cross-Domain. Voting on every step gives +0.2 to +4.8, +1.8 to +6.0 and −0.4 to +4.2.

**Which signal says when to re-check?**

| Split | AUROC, one-call confidence | AUROC, agreement of 5 answers | Steps where all 5 answers agree | Step success on those | Step success on the same number of most confident single answers |
|---|---|---|---|---|---|
| Cross-Task | 0.92 | 0.85 | 227 | 87.2% | 85.5% |
| Cross-Website | 0.94 | 0.88 | 209 | 88.0% | 90.0% |
| Cross-Domain | 0.91 | 0.87 | 213 | 87.8% | 85.4% |

**What this shows**
- **Re-asking the least confident half of steps adds 2 to 3 points of step success with no extra training, at 3 model calls per step.** The gain is significant on Cross-Task and Cross-Website. On Cross-Domain it is the same size but within noise. Voting on every step costs 5 calls and adds no more on average.
- **The model's own confidence is the right trigger.** A single call's confidence separates right from wrong answers better than whether five reshuffled answers agree (AUROC 0.91 to 0.94 against 0.85 to 0.88). On its most confident ~45% of steps, about 85 to 90% of answers are fully correct. So the agent can decide when to check its work from one call, and spend extra calls only where they are needed.
- **How you re-ask matters.** Showing the model only the elements it had already picked (*shortlist*) does worse than the single answer: it drops correct first answers about as often as it fixes wrong ones. Gating the shortlist to low-confidence steps only brings it to between −0.4 and +0.4.
- **Re-asking has a ceiling.** On steps where the five answers disagree, the correct element is among them less than half the time. Those steps need a check after a real action (does the page change as expected?) rather than more votes. That is the next stage.

**Setup and limits**
- **Run:** one RTX 6000 Ada with the Table 1 epoch-2 adapter, seed-42 samples of 500 steps, and sampling at temperature 0.1. The per-step answers are in [`web_vla_agent/results/table3/`](web_vla_agent/results/table3/), and `python scripts/make_table3.py` builds the tables.
- **The baseline was re-measured, not copied from Table 1.** Its step success differs from Table 1 by −2.6 to +4.8 points. That comes from sampling, the GPU (bfloat16 here, float16 on the T4) and the dataset loader keeping a slightly different set of steps (472, 485 and 473 here, against 476, 476 and 467). Compare rows within Table 3 only.
- Offline only: these runs click nothing. Table 4 measures the checks on real clicks.

**Table 4. Live tasks on a small test shop: do the action checks help? (task success %)**

The agent works through a real Chromium browser on the *Corner Shop*, a small shop written for this test ([`benchmarks/shop/`](web_vla_agent/benchmarks/shop/)). It does 12 tasks, such as "Add a Grey Hoodie in size Large to the cart", under five conditions. Three of them break something on purpose. Success is read from the shop's own cart and order, not from what the agent says.

| Condition | No checks | Vote only | Action checks only | Both |
|---|---:|---:|---:|---:|
| Clean | 72.2 | 72.2 | 72.2 | 72.2 |
| Buttons ignore script clicks | 0.0 | 0.0 | **63.9** | **63.9** |
| Fields ignore script typing | 66.7 | 66.7 | 69.4 | 72.2 |
| Cart link leads to a 404 | 66.7 | 66.7 | 72.2 | 72.2 |
| Reworded labels (nothing broken) | 66.7 | 66.7 | 66.7 | 69.4 |
| **All** | **54.4** | **54.4** | **68.9 (+14.4)** | **70.0 (+15.6)** |
| Mean seconds per task | 3.2 | 5.2 | 5.4 | 7.4 |

Each condition is 36 episodes per agent (12 tasks, 3 seeds), 720 in total. Resampling whole tasks gives 95% intervals of +8.9 to +20.0 for the action checks and +9.4 to +21.7 for both. These intervals are over tasks because the three seeds of one task are not independent.

**What this shows**
- **The action checks rescued 26 episodes and lost none.** Nine of the 12 tasks improved and none got worse.
- **Almost all of the gain comes from one failure.** 23 of the 26 rescues are buttons that ignore script clicks, where the checks redo the click with a real mouse event. The gains on typing (1 episode) and the 404 link (2 episodes) are too small to conclude anything.
- **The vote alone did not help here.** It won one episode, lost one, and took 2 seconds longer per task. Table 3's gain on Mind2Web did not carry over to these short tasks.
- **Three tasks failed for every agent under every condition:** applying a coupon, placing an order, and buying the tote from start to finish. They fail in the clean shop too. On the coupon, the model presses "Apply coupon" without typing the code. The checks can repair an action that didn't work, but not a wrong plan.

**Setup**
- **Run:** one RTX 6000 Ada with the Table 1 epoch-2 adapter, at most 12 steps per task, and the same seed for all four agents. The shop's traps were built to match the failures the checks look for, so these numbers measure the repair, not how often real sites fail this way.
- **Pilot:** a short pilot on seed 99, not counted here, led to three changes. Product names became links, failed elements stay hidden for the rest of the task, and one blocked step no longer ends a task. The setup was then fixed for seeds 0 to 2.
- **One crash:** the run stopped at episode 222 on an unreadable model answer. That line was fixed and the run continued, keeping the finished episodes.
- **The shop is solvable:** `tests/test_shop_live.py` completes every task under every condition with a script.
- Every episode with its steps is in [`web_vla_agent/results/table4/`](web_vla_agent/results/table4/), and `python scripts/make_table4.py` rebuilds the table.

---

## Demo / Screenshots

Step-by-step screenshots from multi-task runs are saved by the agent and a few are committed in [`web_vla_agent/inference_output/`](web_vla_agent/inference_output/).

| Task: search DuckDuckGo for "Python tutorials" (step 1, `TYPE`) | Task: search Wikipedia for "Machine Learning" (step 1, `TYPE`) |
|---|---|
| ![DuckDuckGo TYPE step](web_vla_agent/inference_output/task_01/step_01_TYPE_c10.png) | ![Wikipedia TYPE step](web_vla_agent/inference_output/task_02/step_01_TYPE_c47.png) |

File names follow `step_<n>_<ACTION>_c<candidate>.png`.

The [project site](https://simran-kalkeri.github.io/web-vla-agent/) has the full Wikipedia run as a step-through, and a stage-by-stage view of one step built from the real prompt and code.

---

## Tech Stack

| Layer | Technologies |
|---|---|
| **Frontend** | None (command-line tool) |
| **Backend** | Python 3.10+, asyncio, Playwright (Chromium), BeautifulSoup4 + lxml |
| **ML / AI** | PyTorch, Hugging Face Transformers, PEFT (LoRA), bitsandbytes (4-bit QLoRA), Accelerate, Hugging Face Datasets; Qwen3-VL-2B-Instruct; optional Groq API (`qwen/qwen3.8-27b`) and sentence-transformers |
| **Database** | None |
| **Tools & DevOps** | YAML config + dataclasses, structured JSON-lines logging, optional Weights & Biases, pytest, ruff, setuptools (`pyproject.toml`) |

---

## Project Structure

```
web-vla-agent/
├── README.md
├── requirements.txt               # Pinned core ML dependencies
├── docs/                          # Project site (GitHub Pages): index.html + assets/
└── web_vla_agent/                 # Project root (run commands from here)
    ├── main.py                    # Prints the available commands
    ├── pyproject.toml             # Package metadata, dependencies, console scripts
    ├── configs/
    │   └── default.yaml           # Model, training, data, browser, uncertainty, Groq settings
    ├── data/
    │   ├── mind2web_loader.py     # Multimodal-Mind2Web loading, candidate + trajectory building
    │   ├── preprocessing.py       # HTML/DOM parsing, screenshot processing
    │   └── augmentation.py        # DOM / visual / text augmentation
    ├── environment/
    │   ├── playwright_env.py      # Gym-like Playwright browser env (+ mock mode)
    │   └── dom_serializer.py      # Structured DOM serialization with bounding boxes
    ├── models/
    │   ├── vla_model.py           # Qwen-VL wrapper: QLoRA/LoRA, generation, loss
    │   ├── backbone.py            # dtype choice, LoRA target selection, image token budget
    │   ├── groq_model.py          # Groq cloud backend with the same interface
    │   ├── prompt_builder.py      # Candidate-based multimodal prompts
    │   ├── action_decoder.py      # Robust JSON parsing + validation
    │   ├── uncertainty.py         # Log-prob and beam-disagreement confidence
    │   ├── candidate_ranker.py    # Optional semantic candidate ranking
    │   └── task_planner.py        # Optional subgoal planner
    ├── training/
    │   └── train_supervised.py    # Stage 1 / Stage 2 imitation learning
    ├── evaluation/
    │   └── evaluate.py            # Offline metrics on Mind2Web splits
    ├── inference/
    │   ├── run_agent.py           # Run the agent on one URL + task
    │   ├── run_tasks.py           # Run a JSON list of tasks sequentially
    │   └── action_checks.py       # Checks before and after each live action
    ├── memory/
    │   └── failure_detector.py    # Loop / stale-state / error-page detection
    ├── utils/
    │   ├── config.py              # Dataclass config + YAML overlay (VLA_CONFIG)
    │   └── logging.py             # Console + JSONL logging, timers
    ├── benchmarks/
    │   ├── shop/                  # The Corner Shop, a small static test shop
    │   └── shop_tasks.py          # Its 12 tasks, conditions and goal checks (Table 4)
    ├── scripts/
    │   ├── shop_benchmark.py      # Live runs on the test shop (Table 4)
    │   ├── make_table4.py         # Builds Table 4 from the episodes
    │   ├── diagnose_data.py       # Dataset inspection helper
    │   ├── smoke_backbone.py      # GPU smoke test: load, LoRA, generate, one train step
    │   └── kaggle/                # Run jobs on a Kaggle T4 from your machine
    ├── tests/
    │   ├── test_smoke.py          # CPU-only smoke tests (no model download)
    │   ├── test_lora_targets.py   # LoRA targets, dtype and image-budget helpers
    │   └── test_evaluate_resume.py  # Evaluation resume / API-error handling
    ├── report/
    │   └── architecture_report.tex  # Architecture and defect-audit report
    ├── inference_output/          # Example step screenshots from agent runs
    └── README.md                  # Earlier, more detailed module-level notes
```

---

## Installation & Setup

### Prerequisites
- Python 3.10+
- Git
- For training/inference: a CUDA GPU. A free Kaggle T4 (16 GB) is enough for the 2B model with 4-bit QLoRA; see [Run on Kaggle](#run-on-kaggle). CPU works for unit tests and mock runs but is too slow for the model.
- For the Groq backend: a Groq API key (no GPU needed).
- Internet access on first run to download `Qwen/Qwen3-VL-2B-Instruct` and `osunlp/Multimodal-Mind2Web` from Hugging Face.

### Steps

```bash
# 1. Clone
git clone https://github.com/simran-kalkeri/web-vla-agent.git
cd web-vla-agent

# 2. Create a virtual environment
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1

# 3. Install all runtime dependencies (pinned)
pip install -r requirements.txt
pip install sentence-transformers       # optional, for the semantic candidate ranker
pip install pytest                      # for tests

# 4. Install the browser
python -m playwright install chromium

# 5. Work from the project directory (imports are relative to it)
cd web_vla_agent

# 6. Optional: install the package to get the vla-train / vla-eval / vla-agent commands
pip install -e .
```

> On macOS, `bitsandbytes` is not available: skip it and set `model.use_qlora: false` in the config.
>
> On a campus or corporate network that intercepts HTTPS (Hugging Face downloads fail with certificate errors), add `--insecure-ssl` to the training / evaluation commands or set `VLA_INSECURE_SSL=1`. Certificate checks are on by default.

### Environment variables

| Variable | Required | Purpose |
|---|---|---|
| `GROQ_API_KEY` | For `--backend groq` | Groq API key. Can also be placed in a `.env` file (loaded with `python-dotenv`). |
| `VLA_CONFIG` | No | Path to a custom YAML config (otherwise `configs/default.yaml` / `--config`). |
| `WANDB_API_KEY` | No | Only if you enable `logging.use_wandb`. |

Example `.env` (never commit it):

```bash
GROQ_API_KEY=your_groq_api_key_here
```

### Configuration
All hyperparameters live in [`web_vla_agent/configs/default.yaml`](web_vla_agent/configs/default.yaml). Key defaults:

| Section | Defaults |
|---|---|
| `model` | `Qwen/Qwen3-VL-2B-Instruct`, `dtype: auto`, QLoRA 4-bit, LoRA r=16 / alpha=32, `max_new_tokens=256`, `temperature=0.1` |
| `training` | Stage 1: 3 epochs, Stage 2: 5 epochs, lr `2e-4`, batch 1 x grad-accum 8, `max_seq_length=2048`, checkpoints in `checkpoints_v2/` |
| `data` | `osunlp/Multimodal-Mind2Web`, 64 candidates (1 positive + 63 negatives), up to 120 DOM nodes, 10 history actions |
| `environment` | `headless: false`, 1280x720 viewport, 30 s action timeout, 600 s episode timeout, `max_steps: 30` |
| `uncertainty` | log-prob threshold `-2.0`, beam width 3, max 2 regenerations |
| `groq` | `qwen/qwen3.8-27b`, `temperature=0.2` |

---

## Usage

All commands are run from `web-vla-agent/web_vla_agent/`.

### Run the agent on a live site (cloud backend, no GPU)

```bash
python -m inference.run_agent \
    --backend groq \
    --url "https://duckduckgo.com" \
    --task "Search for Python tutorials" \
    --max-steps 10
```

### Run the agent with the local model

```bash
# Base model
python -m inference.run_agent --url "https://example.com" --task "Open the contact page" --device cuda

# With a fine-tuned LoRA checkpoint
python -m inference.run_agent --url "https://example.com" --task "Open the contact page" \
    --checkpoint checkpoints_v2/<checkpoint_dir> --device cuda

# Mock browser (no Playwright window)
python -m inference.run_agent --url "https://example.com" --task "Click the most relevant link" --mock
```

`run_agent.py` options: `--url` (required), `--task` (required), `--backend {local,groq}`, `--groq-model`, `--device` (default `cpu`), `--checkpoint`, `--mock`, `--max-steps`, `--config`, `--output-dir` (default `inference_output`).

### Run several tasks in sequence

Create `tasks.json`:

```json
[
  {"url": "https://duckduckgo.com", "task": "Search for Python tutorials"},
  {"url": "https://en.wikipedia.org", "task": "Search for Machine Learning"},
  {"url": "https://news.ycombinator.com", "task": "Find the top post today"}
]
```

```bash
python -m inference.run_tasks --tasks tasks.json --backend groq --max-steps 10
```

Screenshots for each task are written to `inference_output/task_XX/` and a pass/fail summary table is printed.

### Train

```bash
# Stage 1: single-step imitation (start small to check memory)
python -m training.train_supervised --stage 1 --device cuda --max-samples 200

# Stage 2: multi-step trajectories, continuing from a Stage 1 checkpoint
python -m training.train_supervised --stage 2 --device cuda \
    --checkpoint checkpoints_v2/<stage1_checkpoint>
```

Options: `--config`, `--device` (default `cuda`), `--stage {1,2}`, `--max-samples`, `--checkpoint`, `--insecure-ssl`.

### Evaluate

```bash
# Fine-tuned local model
python -m evaluation.evaluate --split test_task --checkpoint checkpoints_v2/<checkpoint_dir> \
    --device cuda --max-samples 200

# Zero-shot baseline through Groq (no GPU), streaming only the rows it needs
python -m evaluation.evaluate --backend groq --split test_task --streaming \
    --max-samples 100 --resume results/test_task.jsonl --output results/test_task.json
```

Results are saved to `--output` (default `evaluation_results.json`), together with the backend, model and split used.

Self-correcting grounding (Table 3): five answers per step with shuffled candidates, plus the shortlist; `--out` resumes if stopped.

```bash
python scripts/reground_eval.py --split test_task --checkpoint <checkpoint_dir> \
    --max-samples 500 --shuffle-seed 42 --perms 4 --streaming --out results/table3/test_task.jsonl
python scripts/make_table3.py --dir results/table3
```

Live test shop (Table 4): every task, condition and agent; running it again with the same `--out` resumes. It needs Playwright's Chromium and a GPU.

```bash
python scripts/shop_benchmark.py --checkpoint <checkpoint_dir> --seeds 0 1 2 --out results/table4/episodes.jsonl
python scripts/make_table4.py
```

- `--resume FILE` appends each finished sample to `FILE` and skips those samples when the command is run again, so a run that stops on an API quota can continue later.
- Samples where the model call itself fails (rate limit, network) are reported as `api_errors` and are **not** scored as wrong answers.
- Candidate order is seeded from `training.seed`, so repeated runs see identical inputs.
- Groq's free tier allows about 200K tokens per day for the default model; one Mind2Web step with a screenshot and 64 candidates is about 4.5K tokens.

### Run on Kaggle

`scripts/kaggle/run.py` runs any command on a free Kaggle T4 from your machine: it pushes a **private** kernel that clones this repo at a git ref, installs it, runs your commands from `web_vla_agent/`, then downloads `/kaggle/working/out` to `kaggle_runs/<job>/`.

One-time setup: `pip install kaggle`, verify your phone number on Kaggle (needed for GPU and internet), and save an API token (kaggle.com > Settings > API > Create New Token) as `~/.kaggle/kaggle.json` (or, for the newer tokens, as `~/.kaggle/access_token`).

```bash
cd web_vla_agent

# Smoke test the backbone: load, LoRA, generate, one training step
python scripts/kaggle/run.py smoke --ref main \
    --cmd "python scripts/smoke_backbone.py --out /kaggle/working/out/smoke.json"

# Zero-shot evaluation on 200 test_task steps
python scripts/kaggle/run.py eval-zeroshot --ref main \
    --cmd "python -m evaluation.evaluate --split test_task --streaming --max-samples 200 --device cuda --output /kaggle/working/out/test_task.json --resume /kaggle/working/out/test_task.jsonl"
```

### Action space

| Action | Example output |
|---|---|
| `CLICK` | `{"action": "CLICK", "candidate": 3}` |
| `TYPE` | `{"action": "TYPE", "candidate": 0, "value": "Brooklyn"}` |
| `SELECT` | `{"action": "SELECT", "candidate": 8, "value": "Economy"}` |
| `SCROLL` | `{"action": "SCROLL"}` |
| `STOP` / `DONE` | `{"action": "STOP"}` |

### Python API

```python
import asyncio
from inference.run_agent import VLAAgent
from utils.config import load_config

agent = VLAAgent(config=load_config(), device="cpu", use_mock=False, backend="groq")
agent.load_model()
result = asyncio.run(agent.run_task(url="https://duckduckgo.com",
                                    task="Search for Python tutorials",
                                    max_steps=10))
print(result["success"], result["total_steps"], result["final_url"])
```

---

## API Documentation

Not applicable. This project does not expose an HTTP API; it is driven from the command line or the Python API shown above.

---

## Testing

From `web_vla_agent/`:

```bash
# All tests with pytest
pytest -q

# Built-in smoke harness (CPU only, no model or dataset download)
python -m tests.test_smoke

# LoRA target-module discovery tests
python -m tests.test_lora_targets
```

The smoke tests cover imports, config loading, DOM serialization, the mock browser environment, prompt building, action decoding, uncertainty, the failure detector and candidate-format alignment between training and inference.

`tests/test_action_checks.py` covers the action checks and the agent's recovery with a scripted page and model. `tests/test_action_checks_live.py` runs the checks on the trap page in headless Chromium. It is skipped unless Playwright's browser is installed:

```bash
pip install playwright && python -m playwright install chromium-headless-shell
pytest -q tests/test_action_checks_live.py tests/test_shop_live.py
```

---

## Deployment

The [project site](https://simran-kalkeri.github.io/web-vla-agent/) is a static page in `docs/`, served by GitHub Pages from the `main` branch. Its numbers come from `results/table1/`; after adding results, regenerate them with `python scripts/build_site_data.py`.

There is no deployment configuration (Dockerfile, CI or cloud config) for the agent itself. General guidance:

- **Training** is best run on a single CUDA GPU machine or cloud GPU instance. Install the dependencies above, then run the training commands; checkpoints are written to `training.checkpoint_dir`.
- **Running the agent** on a server needs Playwright's Chromium (`python -m playwright install --with-deps chromium` on Linux) and `environment.headless: true` in the config.
- **GPU-free deployment** is possible with `--backend groq`; provide `GROQ_API_KEY` through the environment or a secrets manager rather than a committed `.env`.

---

## Contributing

Contributions are welcome.

1. Fork the repository and create a feature branch: `git checkout -b feature/my-change`.
2. Keep changes focused; follow the existing style (`ruff` line length 100, Python 3.10 target).
3. Run `pytest -q` (and `python -m tests.test_smoke`) before submitting.
4. Commit with a clear message and open a pull request describing what changed, why, and how you tested it.
5. For larger changes (new backends, training stages), please open an issue first to discuss the approach.

---

## Roadmap / Future Improvements

- Implement **Stage 3 RL fine-tuning** (reserved in the config; `pyproject.toml` lists an `rl` extra with Gymnasium and Stable-Baselines3).
- Enable the **semantic candidate ranker** and **task planner** in the default inference path and measure their effect.
- Fine-tune on the **full training set** and over several seeds, and run **Stage 2** (multi-step) training.
- Evaluate with the standard Mind2Web **candidate-ranking** setup so results compare with published work.
- Teach the model multi-field forms (the coupon and order tasks in Table 4) and a **STOP** action so it knows when a task is done.
- Measure the live checks on real websites, and add a **task-level success metric** to `run_tasks.py`.
- Add CI to run the smoke tests on every push.

---

## License

Released under the [MIT License](LICENSE).

---

## Contact / Author

**Simran Kalkeri**
- GitHub: [@simran-kalkeri](https://github.com/simran-kalkeri)
- LinkedIn: [simran-kalkeri](https://www.linkedin.com/in/simran-kalkeri/)
