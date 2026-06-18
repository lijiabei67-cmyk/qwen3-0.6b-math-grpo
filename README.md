# Qwen3-0.6B Math Reasoning — SFT + GRPO Fine-Tuning

Fine-tuning **Qwen3-0.6B-Base** into a math-reasoning model through a full data-engineering and post-training pipeline. Starting from 100,000 raw web-scraped math documents, the project builds a clean instruction dataset and applies a two-stage **SFT → GRPO** recipe.

The final model reaches **55.2%** on the `valid_1000` evaluation set, up **+17.0 points** from the 38.2% baseline, and learns to **abstain** on unsolvable questions (69.2% None-detection, 4.3% false-positive rate).

> **Note on weights:** this repository ships the tokenizer and model configuration only. The fine-tuned `model.safetensors` (~1.2 GB) is not committed due to GitHub size limits. The weights are available on request — contact **12313251@mail.sustech.edu.cn**.

---

## Results

| Metric | Score |
|---|---|
| **valid_1000 (Overall)** | **55.2%** |
| Baseline (Qwen3-0.6B-Base) | 38.2% |
| **Improvement** | **+17.0 pp** |
| None-detection rate | 69.2% |
| False-positive rate | 4.3% |
| Weird-character rate | 0% |
| valid_gsm8k (grade school) | 67.8% |
| valid_math (high school) | 66.8% |
| valid_math_level3 | 57.4% |
| valid_math_level4 | 42.6% |
| Olympiad | 15.9% |

### Training progression

| # | Model | Method | Overall |
|---|---|---|---|
| 1 | Base (Qwen3-0.6B) | — | 36.2% |
| 2 | SFT Coldstart | SFT 3ep | 39.5% |
| 4 | GRPO from Base | GRPO 5ep | 46.6% |
| 7 | GRPO Mixed | SFT → GRPO | 55.7% |
| **12** | **Final (selected)** | **SFT → GRPO → GRPO cont** | **55.2%** |

---

## Model details

| Field | Value |
|---|---|
| Base model | `Qwen/Qwen3-0.6B-Base` |
| Architecture | `Qwen3ForCausalLM` |
| Parameters | ~0.6B (596M) |
| Hidden size / Layers | 1024 / 28 |
| Attention | 16 heads, 8 KV heads (GQA) |
| Vocab size | 151,936 |
| Context length | 32,768 |
| Dtype | bfloat16 |
| Task | English math word problems & equation solving |
| Special ability | Abstains (`None`) on unsolvable / under-specified questions |

---

## Pipeline overview

```
Raw data (100,000 web math documents, Nemotron-CC-Math-v1)
  → Stage 1: rule filtering + long-doc semantic chunking   (100k → 91.3k)
  → Stage 2: text cleaning (7 rules, LaTeX normalization)   (91.3k → 91.3k)
  → Stage 3: 3-stage hybrid classification (rules + LLM)    (91.3k → 75.1k)
  → Cold-start extraction (9 strategies + 10-layer gating)  → 8,323 samples
  → Manual fine annotation                                  → 610 + 120 General + 30 None
  → SFT (None + Math)
  → GRPO (verl, K=10, reward v2)
  → GRPO continue
  → Final model (55.2%)
```

### Data engineering (100k → ~9k high-quality samples)

- **Stage 1 — Filtering & chunking.** Four rule filters (length, quality score, noise density, math density) drop 13.7% of inputs; 253 textbook-length documents are semantically chunked into 5,320 blocks.
- **Stage 2 — Cleaning.** Seven conservative cleaning rules (nav/UI stripping, CMS markup, forum metadata, wrong-answer removal, LaTeX delimiter normalization). 100% retention — proof the rules are conservative by design.
- **Stage 3 — Classification.** A three-stage hybrid (rule pre-classification → batched LLM inference → heuristic fallback) sorts data into 6 categories, keeping 75,149 records (82.3%).
- **Cold-start extraction.** 9 extraction strategies feed a **10-layer quality gate** (`\boxed{}` enforcement, length bounds, math density, noise/forum filtering, self-correction detection, Q-A consistency). Yields 8,323 spotless seed samples.
- **Manual annotation.** Hand-extracted 610 verified (question, solution, answer) triples + 120 General QA + 30 None-class samples for abstention training.

### Post-training (SFT → GRPO)

- **SFT alone is not enough.** On a 0.6B model, SFT only fits the data distribution (39.5%, barely above baseline). The key signal: Base pass@5 = 62.6% — the model *can* solve, it just samples unstably under greedy decoding.
- **GRPO closes the greedy / pass@k gap.** Group Relative Policy Optimization (DeepSeek-R1's algorithm) samples K answers online and optimizes the generation distribution directly. GRPO from Base alone hit 46.6%.
- **Order matters for abstention.** Building math ability with GRPO *first*, then teaching `None` with SFT, then GRPO again. Reversing the order blows the false-positive rate up to 45%+.
- **Reward function went through 3 iterations** to defeat reward hacking: length penalty, false-positive penalty (the harshest single penalty, −0.8), and a Unicode whitelist that killed garbage-character injection (43.5% → 0%).

For the full methodology, design decisions, and lessons learned, see [**`docs/PROJECT_REPORT.md`**](docs/PROJECT_REPORT.md).

---

## Usage

The fine-tuned model uses the Qwen3 chat template with a **single user turn (no system message)** — matching the training-time format exactly.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_DIR = "."  # this repo + the model.safetensors weights (request separately)

tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_DIR, dtype=torch.bfloat16, low_cpu_mem_usage=True
).eval()

prompt = tokenizer.apply_chat_template(
    [{"role": "user", "content": "Solve the equation 2x + 5 = 13. Show your reasoning step by step."}],
    tokenize=False,
    add_generation_prompt=True,
)
inputs = tokenizer(prompt, return_tensors="pt")
out = model.generate(
    **inputs, max_new_tokens=256,
    temperature=0.7, top_p=0.9, repetition_penalty=1.1, do_sample=True,
    pad_token_id=tokenizer.eos_token_id,
)
print(tokenizer.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True))
```

A streaming reference script is provided in [`verify_local.py`](verify_local.py):

```bash
# drop model.safetensors into this directory first, then:
python verify_local.py "Solve 2x + 5 = 13"
python verify_local.py          # runs the default test question
```

### Capability boundaries

The model is strong on **in-distribution equation solving and step-by-step word problems**, but can hallucinate on pure mental arithmetic, questions with `$` currency symbols, or out-of-distribution prompts. Examples that work reliably:

- `Solve 2x + 5 = 13` → x = 4 ✅
- `A box has 6 rows with 4 apples each. How many apples in total?` → 24 ✅
- `Tom has 15 apples and gives away 6. How many are left?` → 9 ✅

---

## Repository contents

```
.
├── README.md                 # this file
├── config.json               # Qwen3 model configuration
├── generation_config.json    # default generation parameters
├── tokenizer.json            # fast tokenizer
├── tokenizer_config.json     # tokenizer configuration (chat template)
├── vocab.json                # BPE vocabulary
├── merges.txt                # BPE merges
├── verify_local.py           # streaming inference / smoke-test script
└── docs/
    └── PROJECT_REPORT.md      # full data + training methodology
```

The model weights (`model.safetensors`, ~1.2 GB) are **not** in this repository — see the note at the top.

---

## Tech stack

`Qwen3-0.6B-Base` · `SFT` · `GRPO` · `verl 0.7.1` · `DeepSpeed` · `vLLM` · `HuggingFace Transformers`

## Acknowledgements

- Base model: [Qwen/Qwen3-0.6B-Base](https://huggingface.co/Qwen/Qwen3-0.6B-Base) by Alibaba's Qwen team.
- Source data: `Nemotron-CC-Math-v1`.
