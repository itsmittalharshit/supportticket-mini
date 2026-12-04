# SupportTicket-Mini
### Supervised Fine-Tuning vs Knowledge Distillation on a 1.5B language model — built from scratch on a MacBook Air

I taught a small language model (**Qwen2.5-1.5B-Instruct**) to read messy customer complaint emails and turn them into clean, structured JSON. I trained it in two different ways and compared them fairly:

1. **SFT (Supervised Fine-Tuning)** — the student only sees the correct answers ("hard targets").
2. **KD (Knowledge Distillation)** — the student sees the correct answers **and** the full probability distribution of a bigger teacher model (**Qwen2.5-3B-Instruct**), i.e. *how sure* the teacher was about every possible next token ("soft targets").

The goal was **learning**, not showing off. So there is no PEFT, no Hugging Face `Trainer`, no TRL. I wrote LoRA, the training loop, both loss functions and the evaluation myself, in plain PyTorch. `transformers` is only used to load the model weights and the tokenizer.

Everything ran on a **MacBook Air M4 (256 GB)** using Apple's GPU (MPS).

---

## Results in one table

Tested on 112 emails the models never saw during training.

| Metric | Zero-shot (no training) | SFT | KD |
|---|---|---|---|
| Valid JSON (raw output, no clean-up) | 70.5% | **100%** | **100%** |
| Category matches teacher | 76.8% | 89.3% | **91.1%** |
| Urgency matches teacher | 72.3% | 78.6% | 78.6% |
| Sentiment matches teacher | 72.3% | 89.3% | **90.2%** |
| Location matches teacher | 50.9% | **92.0%** | 90.2% |
| **All 4 fields correct** | 25.9% | 58.9% | **59.8%** |
| `action_required` word overlap (F1) | 29.2% | 52.4% | 52.4% |
| Average output length (tokens) | 58.3 | **49.3** | 55.7 |
| Output starts in compact JSON style | 0% | **100%** | 0% |

**The three things I learned:**

1. **Fine-tuning is a huge win.** With only 408 synthetic examples, training 0.28% of the weights for about 22 minutes on a laptop, "all 4 fields correct" more than doubled (25.9% → ~59%) and valid JSON went from 70.5% to 100%.
2. **SFT and KD are statistically tied here.** On category, the two students disagreed on only 2 emails (McNemar p = 0.50). On all four fields, p = 1.0. With 112 test emails, the small gaps in the table are noise.
3. **Distillation copies the teacher's *habits*, not just its knowledge.** My training labels were compact JSON (`{"category": ...`). The teacher naturally writes indented JSON (`{` + newline). The KD student picked up the teacher's indented style on **100%** of test emails, even though every hard label was compact. Its output is still valid, but 13% longer, so it is slower per ticket.

---

## How the project works

```mermaid
flowchart LR
    A[Random spec<br/>category, urgency,<br/>sentiment, location, style] --> B[Teacher 3B<br/>writes an email]
    B --> C[Teacher 3B<br/>extracts JSON]
    C --> D[(560 examples<br/>448 train / 112 test)]
    D --> E[SFT student<br/>cross-entropy only]
    D --> F[Teacher top-20<br/>soft targets cached]
    F --> G[KD student<br/>cross-entropy + KL]
    D --> H[Zero-shot student<br/>no training]
    E & G & H --> I[Evaluation on<br/>112 test emails]
```

**The task.** Input is a customer email. Output is:

```json
{"category": "Network Outage", "urgency": "High", "sentiment": "Angry",
 "location": "Seattle, WA", "action_required": "Dispatch a technician to check the regional fiber hub."}
```

Labels come from fixed lists, so accuracy can actually be measured:

- **category** (10): Network Outage, Slow Speed, Billing Error, Refund Request, Hardware Failure, Account Access, Installation Request, Cancellation Request, Plan Upgrade, General Inquiry
- **urgency** (4): Low, Medium, High, Critical
- **sentiment** (4): Positive, Neutral, Frustrated, Angry
- **location**: `"City, ST"` or `null`
- **action_required**: one free-text sentence

---

## Important design decisions (and why)

| Decision | Why |
|---|---|
| **Teacher is Qwen2.5-3B, not Llama-3-8B or Mistral-7B** | Logit distillation compares the teacher's and the student's probability for *each token in the vocabulary*. That only works if both use the **same tokenizer**. Llama and Mistral have their own vocabularies, so token #5021 means something different in each. Qwen 3B and Qwen 1.5B share one vocabulary (I checked: `same vocab: True`). |
| **3B teacher, not 7B/8B** | An 8B model in 16-bit needs about 16 GB just for its weights, which doesn't fit on a MacBook Air alongside macOS. The 3B model needs about 6 GB. |
| **We pick the labels first, then the teacher writes the email** | This gives a "ground truth" (the spec) that is separate from the teacher's own prediction, so we can measure the teacher too. |
| **Train on the teacher's JSON, not on the spec** | Distillation means "copy the teacher". Both students learn from the same teacher answers, so the comparison is fair. |
| **Cache only the teacher's top-20 tokens** | The full teacher output is 151,936 numbers per token, which would be about 8 GB on disk for this dataset. The top 20 hold 95.6% of the probability and take about 3 MB. |
| **Same settings for SFT and KD** | Same data, same validation split, same LoRA size, same learning rate, same epochs, same seed, same batch order. The **only** difference is the loss function. |
| **LoRA written by hand** | So I understand exactly which weights train and why it fits in memory. |

---

## Setup

**Hardware:** MacBook Air M4, 256 GB SSD, Apple GPU via PyTorch MPS.
**Python:** 3.15 (3.11+ works).

```bash
git clone https://github.com/<your-username>/supportticket-mini.git
cd supportticket-mini
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# Check the Apple GPU is visible (should print True)
python -c "import torch; print(torch.backends.mps.is_available())"
```

The models download automatically from Hugging Face the first time (about 3 GB for the student and 6 GB for the teacher). No login is needed.

### Run order

| Script | What it does | Time on M4 Air |
|---|---|---|
| `01_inspect_model.py` | Look inside the student: tokens, chat template, architecture, logits, temperature | ~6 min (first run includes download) |
| `02_generate_dataset.py` | Teacher writes 560 emails and labels them | the longest step (hours); can be stopped and resumed |
| `03_split.py` | Clean, check teacher quality, split train/test | seconds |
| `data_inspect.py` | Show where the teacher disagreed with the spec | seconds |
| `04_test_lora.py` | Four tests that prove the hand-written LoRA is correct | ~11 s |
| `05_train_sft.py` | SFT training (run with `DEBUG_OVERFIT=True` first) | 1.5 min debug, ~22.5 min full |
| `06_cache_teacher.py` | Save the teacher's top-20 soft targets | ~7 min |
| `07_train_kd.py` | Distillation training | ~22.5 min |
| `08_evaluate.py` | Compare zero-shot vs SFT vs KD | ~12 min |

### Project structure

```
supportticket-mini/
├── common.py               # labels, system prompt, JSON parsing — shared by every script
├── lora.py                 # LoRA from scratch: LoRALinear, add_lora, save/load
├── train_utils.py          # data encoding, padding, sft_loss, kd_loss — shared by SFT and KD
├── 01_inspect_model.py
├── 02_generate_dataset.py
├── 03_split.py
├── data_inspect.py
├── 04_test_lora.py
├── 05_train_sft.py
├── 06_cache_teacher.py
├── 07_train_kd.py
├── 08_evaluate.py
├── data/
│   ├── all.jsonl           # all 560 generated examples
│   ├── train.jsonl         # 448 (408 train + 40 validation)
│   ├── test.jsonl          # 112
│   └── preds_*.jsonl       # each model's raw test outputs
└── checkpoints/
    ├── sft_lora.pt         # SFT LoRA weights only (~17 MB)
    ├── kd_lora.pt          # KD LoRA weights only (~17 MB)
    ├── teacher_topk.pt     # cached teacher soft targets (~3 MB)
    ├── sft_log.json, kd_log.json
    └── results.json        # final metrics table
```

Why `common.py` and `train_utils.py` exist: if the training prompt and the evaluation prompt differ by even one word, the results don't count. Both training scripts must also prepare data in exactly the same way. Keeping that code in one place prevents silent mismatches.

---

## Step by step: what each output taught me

### Step 1 — Looking inside the model (`01_inspect_model.py`)

**Tokens are not words.**
```
pieces: ['My', ' internet', ' has', ' been', ' dead', ' since', ' Tuesday', ' in', ' Seattle', '.']
tokenizer vocab size: 151665
```
The model never sees text, only these integer IDs. The leading space is part of the token (`' internet'`).

**The chat template is the real prompt.** The list of messages becomes one long string with special markers:
```
<|im_start|>system
You are a support ticket triage system. ...<|im_end|>
<|im_start|>user
Hello, my bill is wrong.<|im_end|>
<|im_start|>assistant
```
The model was trained on exactly this format. `<|im_start|>assistant` tells it "your turn now", and `<|im_end|>` is how it says "I'm done".

**Architecture:**
```
parameters: 1.54 B  (~3.1 GB in bf16)
layers: 28 | hidden size: 1536 | query heads: 12 | key/value heads: 2 | config vocab: 151936
```
- 28 identical decoder layers, each with attention (`q/k/v/o_proj`) and an MLP.
- There are 12 query heads but only 2 key/value heads. This is *grouped-query attention*: it saves memory, which is why `k_proj` outputs only 256 numbers while `q_proj` outputs 1536.
- The config vocab (151,936) is bigger than the real vocab (151,665). The embedding table is padded with unused rows to a GPU-friendly size.

**Logits are the model's real output.**
```
logits shape: (1, 176, 151936)
```
That's one score for every vocabulary token, at every position: "what comes next here?"

**Temperature, the key idea behind distillation:**
```
T=0.5: [('```', 0.877), ('{\n', 0.119), ('-', 0.005), ...]
T=1.0: [('```', 0.687), ('{\n', 0.253), ('-', 0.05), ...]
T=2.0: [('```', 0.422), ('{\n', 0.256), ('-', 0.114), ...]
T=4.0: [('```', 0.009), ('{\n', 0.007), ('-', 0.005), ...]
```
- At low T the top token takes almost everything.
- At T=2 you can see the runner-up tokens. This is the "dark knowledge": what the model *almost* said. Soft targets pass this on to the student, while a hard label only says "the answer is X".
- At T=4 the probability is spread across all 151,936 tokens and the signal turns into noise. **That's why distillation normally uses T≈2, and so did I.**

**`generate()` is not magic.** A 6-line loop (run the model → take the top token → append → repeat until `<|im_end|>`) produces the same text.

**The untrained student is decent but messy:**
````
```json
{
  "category": "Network Outage",
  "urgency": "High",
  ...
}
```
````
The content is reasonable, but it wraps the JSON in markdown code fences even though the prompt says "no markdown". Training needs to fix this.

---

### Step 2 — Making the dataset with the teacher (`02_generate_dataset.py`)

Each example takes two calls to the teacher:
1. **Write (creative, temperature 0.9):** "Write a customer email about *this* problem, in *this* mood, in *this* style." The spec is chosen by us, with categories cycled so the classes are perfectly balanced. Eight writing styles add variety: blunt, rambling, formal, typos, sarcastic, elderly, bullet points, mixed issues.
2. **Label (deterministic, greedy):** "Extract the JSON from this email." This is the teacher's answer, and it's what the students learn to copy.

Every example is written to disk immediately, so the script can be stopped and resumed.

**Lesson:** test with 5 examples and *read them* before running 500+.

---

### Step 3 — Checking the data (`03_split.py`, `data_inspect.py`)

```
560 generated, 560 valid (100%)
teacher category  accuracy vs ground truth: 69.6%
teacher urgency   accuracy vs ground truth: 33.0%
teacher sentiment accuracy vs ground truth: 30.5%
```

At first this looked like a bad teacher. Looking at the data showed the real problem was **my data design**:

```
most common confusions (asked for -> teacher said):
   31  General Inquiry        -> Slow Speed
   24  General Inquiry        -> Network Outage
   17  Cancellation Request   -> Network Outage
   15  Refund Request         -> Billing Error
```

- **The email writer drifted.** One email was "asked" to be a *General Inquiry*, but the writer produced a complaint that "my internet speed has dropped drastically". The teacher labelled it *Slow Speed*, which is **correct**. Our spec was wrong.
- **Urgency and sentiment were chosen randomly and independently.** A spec like "Plan Upgrade + Critical + Angry" doesn't produce an email that actually sounds critical and angry. 30–33% is barely above random guessing (25% for 4 classes), which shows the spec hardly shaped the emails.
- **Some labels genuinely overlap.** "Refund *for* a billing error": is it Refund Request or Billing Error? Both answers are defensible.
- **The 3B writer ignored some rules.** It added "Subject:" lines and `[Your Name]` placeholders.

**Lessons:**
- Always look at your data before training on it.
- The spec is a *noisy* ground truth. The main metric has to be **agreement with the teacher**, because that's what both students were trained to do.

Final split: **448 train** (408 for training + 40 for validation) and **112 test**, all classes roughly balanced.

---

### Step 4 — LoRA by hand (`lora.py`, `04_test_lora.py`)

**The idea:** keep the original weight matrix `W` frozen and learn a small correction made of two thin matrices:

```
y = W·x  +  (alpha / r) · B·(A·x)        A: r × in,  B: out × r,  r = 16
```

For `q_proj`, that means 49,152 trainable numbers instead of 2.36 million.

**The four tests:**
```
trainable: 4,358,144 / 1,548,072,448  (0.282%)    ← matches my hand calculation exactly
max diff with B=0: 0.0                             ← B starts at 0, so the model is unchanged
max diff with random B: 6.953125                   ← the LoRA path is really connected
base weight grad: None                             ← the original weights get no gradient
lora_A grad is set: True
lora_B grad is set: True
```

The hand calculation: per layer, q 49,152 + k 28,672 + v 28,672 + o 49,152 = 155,648. Times 28 layers = **4,358,144**.

**Lessons:**
- **Why B starts at zero and A starts random:** with B = 0 the model begins exactly as the original, so no knowledge is lost at the start. If *both* were zero, every gradient would be zero forever, because A's gradient passes through B and B's gradient depends on A·x. On the very first step only B learns. A starts moving from step 2.
- **Why LoRA fits on a laptop:** the AdamW optimizer stores 2 extra numbers per trainable weight. Full fine-tuning of 1.54B parameters would need about 25 GB. LoRA's 4.4M parameters need about 70 MB.
- **LoRA weights are kept in float32** while the frozen base is bfloat16. Tiny updates would otherwise be lost to bf16 rounding.

---

### Step 5 — SFT training (`train_utils.py`, `05_train_sft.py`)

Key ideas I implemented:
- **Only grade the answer.** Prompt tokens get label `-100` and are ignored by the loss. The model is only scored on the JSON plus `<|im_end|>`, which teaches it to *stop* after the closing `}`.
- **Shift by one.** The logits at position *t* predict token *t+1*. This is the most common bug in hand-written language-model training.
- **Padding and attention masks**, so different-length emails fit in one batch.
- **Gradient accumulation:** add up gradients over several small batches, then take one optimizer step.
- **Learning-rate warm-up, then cosine decay.**
- **Cross-entropy written by hand**, and checked against PyTorch's own version.

**Sanity checks:**
```
GRADED PART: '{"category": "Hardware Failure", "urgency": "High", ... }<|im_end|>'
loss check: mine 0.35224 vs torch 0.35224
```
The graded part is exactly the JSON and nothing else, and my loss matches PyTorch's to 5 decimal places.

**Debug mode: can it memorise one example?**
```
ep 0  step  1/40 | loss 0.3538
ep 9  step 10/40 | loss 0.0085
ep 39 step 40/40 | loss 0.0001
```
Yes. If a model can't memorise one example, there's a bug, and a full run would just waste 20 minutes. **Always run this test first.**

**Full run** (408 examples, 2 epochs, micro-batch 1 × accumulation 4 = effective batch 4, LR 2e-4, 204 steps):

| | Validation loss |
|---|---|
| Before training | 0.5180 |
| After epoch 0 | 0.2589 |
| After epoch 1 | **0.2448** |

- Epoch 0 halved the loss: the model learned the format.
- Epoch 1 helped a little more, and validation loss was still falling, so there was no overfitting.
- The training loss jumps around from step to step (0.09–0.38) because each step only averages 4 examples. Only the trend matters.
- The loss can't reach zero on new emails, because `action_required` can be worded many valid ways and some labels are judgement calls.

GPU memory stayed flat at 4.5–5.7 GB, about 6 seconds per step, ~22.5 minutes in total.

<details>
<summary>SFT training log (every 20 steps)</summary>

```
102 optimizer steps/epoch, 204 total, 20 warm-up
val loss BEFORE training: 0.5180
ep 0 step    1/204 | loss 0.5630 | lr 2.00e-05 | 6s    | GPU mem 4.5 GB
ep 0 step   20/204 | loss 0.2786 | lr 2.00e-04 | 119s  | GPU mem 4.6 GB
ep 0 step   40/204 | loss 0.2473 | lr 1.94e-04 | 239s  | GPU mem 5.6 GB
ep 0 step   60/204 | loss 0.2967 | lr 1.78e-04 | 359s  | GPU mem 4.6 GB
ep 0 step   80/204 | loss 0.2324 | lr 1.52e-04 | 487s  | GPU mem 4.6 GB
ep 0 step  100/204 | loss 0.1854 | lr 1.20e-04 | 611s  | GPU mem 4.6 GB
===== epoch 0 done | val loss 0.2589 =====
ep 1 step  120/204 | loss 0.1643 | lr 8.64e-05 | 762s  | GPU mem 4.6 GB
ep 1 step  140/204 | loss 0.1683 | lr 5.40e-05 | 888s  | GPU mem 4.6 GB
ep 1 step  160/204 | loss 0.1302 | lr 2.69e-05 | 1016s | GPU mem 4.7 GB
ep 1 step  180/204 | loss 0.2010 | lr 8.28e-06 | 1141s | GPU mem 5.7 GB
ep 1 step  200/204 | loss 0.1331 | lr 2.33e-07 | 1273s | GPU mem 4.6 GB
===== epoch 1 done | val loss 0.2448 =====
```
</details>

---

### Step 6 — Saving the teacher's soft targets (`06_cache_teacher.py`)

Running the teacher (6 GB) and training the student (5 GB) at the same time would push a 16 GB Mac into swap. So I ran the teacher **once**:
- I fed it the exact same token sequence the student trains on. This is called teacher-forcing.
- At every answer position, I saved its **top 20 token IDs and raw scores**.

```
answer tokens: 22532
top-20 coverage of teacher mass at T=2.0: 95.6%
teacher top-1 == target token: 94.8%
teacher's first-choice token at answer position 0: [('{\n', 448)]
```

- **95.6% coverage:** the top 20 tokens hold almost all of the teacher's probability, so K=20 is enough.
- **94.8% top-1 agreement:** the teacher's favourite next token is our target token almost everywhere. That makes sense, because the targets *are* the teacher's answers.
- **The first choice is always `{\n`.** The teacher doesn't use code fences (good), but it wants indented, multi-line JSON, while my targets are compact one-line JSON (`{"`). So at position 0 the two losses will pull in different directions:
  - cross-entropy says "write `{"`";
  - the teacher's soft targets say "write `{` + newline".

  That turned out to matter a lot (see Step 8).

---

### Step 7 — Distillation training (`07_train_kd.py`)

At every answer position:
```
teacher:  p     = softmax(teacher_top20_logits / T)
student:  log q = log_softmax(student_logits / T)   (over the full vocab, read at the teacher's 20 tokens)
KL(p‖q) = Σ p · (log p − log q)
loss    = α · CrossEntropy(hard label)  +  (1 − α) · T² · KL          with α = 0.5, T = 2
```

The **T²** factor (from Hinton et al., 2015) undoes the shrinking of gradients caused by dividing by T. That keeps the two parts of the loss on the same scale.

Every other setting is identical to the SFT run.

```
BEFORE training | val CE 0.5180 | val KD 1.5586     ← same starting point as SFT (fair comparison)
===== epoch 0   | val CE 0.2924 | val KD 0.5567 =====
===== epoch 1   | val CE 0.2688 | val KD 0.5095 =====
```

| | SFT val CE | KD val CE |
|---|---|---|
| Before | 0.5180 | 0.5180 |
| Epoch 0 | 0.2589 | 0.2924 |
| Epoch 1 | **0.2448** | 0.2688 |

- The KL dropped by **67%** (1.56 → 0.51). The student's whole distribution moved much closer to the teacher's.
- KD's cross-entropy ended a little higher than SFT's. That's expected, not a failure: SFT spends 100% of its effort on that one number, while KD splits it 50/50 with matching the teacher.
- The KL can't reach zero, partly because of the built-in `{"` vs `{\n` conflict on every example.

<details>
<summary>KD training log (every 20 steps)</summary>

```
102 steps/epoch, 204 total | ALPHA=0.5 T=2.0 mask=False
BEFORE training | val CE 0.5180 | val KD 1.5586
ep 0 step    1/204 | CE 0.5630 | KD 1.4883 | lr 2.00e-05 | 6s    | 3.5 GB
ep 0 step   20/204 | CE 0.3522 | KD 0.7468 | lr 2.00e-04 | 122s  | 3.5 GB
ep 0 step   40/204 | CE 0.2627 | KD 0.5347 | lr 1.94e-04 | 245s  | 3.5 GB
ep 0 step   60/204 | CE 0.3264 | KD 0.6244 | lr 1.78e-04 | 365s  | 3.5 GB
ep 0 step   80/204 | CE 0.2491 | KD 0.4742 | lr 1.52e-04 | 490s  | 3.5 GB
ep 0 step  100/204 | CE 0.1976 | KD 0.3685 | lr 1.20e-04 | 615s  | 3.5 GB
===== epoch 0 | val CE 0.2924 | val KD 0.5567 =====
ep 1 step  120/204 | CE 0.1752 | KD 0.4386 | lr 8.64e-05 | 766s  | 3.5 GB
ep 1 step  140/204 | CE 0.1886 | KD 0.4151 | lr 5.40e-05 | 892s  | 3.5 GB
ep 1 step  160/204 | CE 0.1732 | KD 0.3866 | lr 2.69e-05 | 1020s | 3.6 GB
ep 1 step  180/204 | CE 0.2634 | KD 0.5561 | lr 8.28e-06 | 1145s | 3.6 GB
ep 1 step  200/204 | CE 0.1706 | KD 0.3802 | lr 2.33e-07 | 1276s | 3.5 GB
===== epoch 1 | val CE 0.2688 | val KD 0.5095 =====
```
</details>

---

### Step 8 — Evaluation (`08_evaluate.py`)

**A trick from Step 4:** I attach LoRA once and swap weights between models:
- zero-shot = LoRA with B = 0, which Test 2 proved is exactly the original model;
- SFT = load `sft_lora.pt` into the LoRA slots;
- KD = load `kd_lora.pt` into the slots.

One model load, three models.

```
metric             zero_shot         sft          kd     teacher
strict_json            70.5%      100.0%      100.0%           -
lenient_json          100.0%      100.0%      100.0%           -
schema_ok             100.0%       99.1%      100.0%           -
starts_compact          0.0%      100.0%        0.0%           -
agree_category         76.8%       89.3%       91.1%           -
agree_urgency          72.3%       78.6%       78.6%           -
agree_sentiment        72.3%       89.3%       90.2%           -
agree_location         50.9%       92.0%       90.2%           -
agree_all4             25.9%       58.9%       59.8%           -
cat_vs_spec            63.4%       72.3%       70.5%       67.0%
action_f1              29.2%       52.4%       52.4%           -
avg_tokens              58.3        49.3        55.7           -
tok/s                   25.5        25.0        25.5           -

McNemar (SFT vs KD):
  category  SFT-only right:   0 | KD-only right:   2 | p = 0.500
  all4      SFT-only right:   3 | KD-only right:   4 | p = 1.000
```

**What the metrics mean:**

| Metric | Question it answers |
|---|---|
| `strict_json` | Does `json.loads(raw_output)` work with no clean-up at all? |
| `lenient_json` | Is there valid JSON somewhere in the output (e.g. inside code fences)? |
| `schema_ok` | Exactly the 5 keys, with only allowed label values? |
| `starts_compact` | Did the output start with `{"` (the style of the training labels)? |
| `agree_<field>` | Does the field match the teacher's answer? (The main metric.) |
| `agree_all4` | Are category, urgency, sentiment *and* location all correct? |
| `cat_vs_spec` | Category vs the original spec (noisy, see Step 3) |
| `action_f1` | Word overlap between the model's `action_required` and the teacher's |

**What I learned from it:**

1. **Fine-tuning fixed the format completely.** Strict JSON went from 70.5% to 100% (no more code fences), and location from 50.9% to ~91%.

2. **SFT vs KD is a tie.** *McNemar's test* only looks at emails where the two models disagree. If they were equally good, each disagreement would be a coin flip. Getting 0 vs 2 happens 50% of the time by pure chance (p = 0.50), so it isn't evidence that KD is better. The honest conclusion is **"no significant difference at n = 112"**.

3. **Why KD didn't help more here:**
   - The teacher's top-1 token matched the label 94.8% of the time. When the teacher is that confident, its soft targets are almost the same as the hard labels, so there's little extra knowledge to pass on.
   - The teacher is only 2× bigger and from the same model family, so there isn't much of a gap to close.
   - **SFT on teacher outputs is already a form of distillation** (called *sequence-level KD*). So this experiment really compares "sequence-level KD" with "sequence-level + token-level KD", and the second step adds little.

4. **The surprise: KD learned the teacher's style.** KD's `starts_compact` is **0%**. Every KD output starts with `{` + newline, the teacher's indented style, even though *every* training label was compact. I expected the cross-entropy half of the loss to win at that first token, and I was wrong. Two forces pushed the same way: the teacher put most of its probability on `{\n`, and the student already leaned that way before training (zero-shot was 0% compact too). SFT, with hard labels only, overrode that habit completely. The result is still valid JSON, but **13% more tokens per answer** (55.7 vs 49.3), so it's slower per ticket.
   > **Distillation transfers the teacher's habits, not just its knowledge — including habits your labels were trying to remove.**

5. **"Disagreeing with the teacher" isn't always "wrong".** An elderly customer asking *how to manage* their service was labelled *Slow Speed* by the teacher, *General Inquiry* by SFT, and *Account Access* by KD. SFT is arguably the most correct, yet it gets scored as wrong. The students even scored higher than the teacher on the noisy spec (72.3% / 70.5% vs 67.0%), though at n = 112 the standard error is about ±4 points, so I don't read much into that.

<details>
<summary>Category disagreements between SFT and KD</summary>

```
TEACHER: Slow Speed     | SFT: General Inquiry  | KD: Account Access
  "Dear Sir/Madam, I am finding it hard to understand how to manage my internet service here in Denver..."

TEACHER: Plan Upgrade   | SFT: Billing Error    | KD: Refund Request
  "hi bro i got my refund so cool lol but uh i was jus checkin here cuz my internet been actin real spazzy..."

TEACHER: Network Outage | SFT: Hardware Failure | KD: Network Outage
  "hey there sorry about dis mess i got a router zomthing brung me here but it crash ed on me..."

TEACHER: Billing Error  | SFT: Refund Request   | KD: Billing Error
  "- Hello, - I'm writing from Austin, TX. - My broadband connection was abruptly cut off last week due to unpaid bills..."
```
All four are messy, genuinely ambiguous emails. These are exactly the cases where small models disagree.
</details>

---

## Limitations (being honest)

- **Synthetic data.** Every email was written by a 3B model, not by real customers. Real tickets are messier and longer.
- **Noisy ground truth.** The email writer often drifted from the requested category, and urgency/sentiment were assigned randomly. So "accuracy vs spec" is unreliable, and the main metric is agreement with the teacher.
- **Small test set (112).** Differences under ~5 points can't be told apart from noise. McNemar confirms this.
- **One run per method.** With different random seeds the gap between SFT and KD might flip.
- **Small teacher–student gap (3B → 1.5B).** KD usually helps more when the teacher is much stronger than the student.
- **Teacher speed was not measured**, so this repo doesn't yet show how much faster the 1.5B student is than the 3B teacher.

## Future work

- [ ] **Masked-KL ablation:** set `MASK_DISAGREE = True` in `07_train_kd.py` to skip the KL term where the teacher's top token differs from the label. I expect `starts_compact` to go back to ~100% with no loss in accuracy, which would prove the style leak comes from those positions.
- [ ] **Measure the teacher** on the test set (tokens/second, average length) to show the speed gain of the smaller student.
- [ ] **Hand-label the 112 test categories** to get a real gold standard (`cat_vs_gold` is already supported in `08_evaluate.py`).
- [ ] **Try α = 0.3 or 0.7 and T = 1 or 3.**
- [ ] **Run 3 seeds per method** and report mean ± spread.
- [ ] **Bigger teacher** (Qwen2.5-7B on a machine with more memory) to see whether a bigger gap makes KD win.
- [ ] **Batched generation with left-padding** to speed up evaluation.

---

## Problems I hit and how I fixed them

| Problem | Cause | Fix |
|---|---|---|
| `LocalEntryNotFoundError` when loading the tokenizer | `HF_HUB_OFFLINE=1` was left in `~/.zshrc` from an older project, so Hugging Face wasn't allowed to download | Commented the line out in `~/.zshrc` and fully quit VS Code (Cmd+Q). VS Code only reads environment variables when it starts. |
| `PermissionError at /Volumes/Harshit_SSD` | `HF_HOME` pointed the model cache at an external SSD that couldn't be written to | Commented out `HF_HOME` so the cache uses the internal disk (`~/.cache/huggingface`) |
| Training suddenly became ~30× slower (24 min for 5 steps) | The Mac ran out of RAM and started swapping to disk. An old Python process was also still holding memory. | Killed old processes, turned on gradient checkpointing, used `MICRO_BATCH = 1`, padded lengths to a multiple of 64 (fewer distinct tensor shapes on MPS), called `torch.mps.empty_cache()` after each step, and printed GPU memory each step to watch it |
| Python 3.15 is very new | Some packages are slow to publish wheels for new Python versions | Installed with `pip install --only-binary=:all:` to fail fast. It worked; a Python 3.12 venv is the backup plan. |
| `FutureWarning: gradient_checkpointing_enable is deprecated` | Newer `transformers` renamed it | Harmless; `activation_checkpointing_enable` is the new name |
| `You are sending unauthenticated requests to the HF Hub` | No Hugging Face token set | Harmless for public models |

**Debugging tips I picked up:**
- Read a Python traceback **from the bottom**: the last line is the real error.
- Before a long training run, check that the model can memorise one example.
- When something slowly gets slower, watch the memory.

---

## Glossary (simple words)

| Term | Meaning |
|---|---|
| **Token** | A piece of text (a word, part of a word, or a symbol) turned into a number |
| **Logits** | The raw score the model gives every possible next token |
| **Softmax** | Turns scores into probabilities that add up to 1 |
| **Temperature (T)** | Divides the scores before softmax. Higher T means a flatter, "softer" distribution |
| **Hard target** | The one correct answer token |
| **Soft target** | The teacher's full probability distribution over possible tokens |
| **Cross-entropy (CE)** | How surprised the model is by the correct answer. Lower is better |
| **KL divergence** | How different two probability distributions are. 0 means identical |
| **SFT** | Training on correct answers only (cross-entropy) |
| **Knowledge distillation (KD)** | Training a small model to copy a big model's probabilities |
| **LoRA** | Freeze the big weight matrices and train small low-rank add-ons instead |
| **Gradient accumulation** | Add up gradients over several small batches before one update |
| **Gradient checkpointing** | Save memory by recomputing some values during the backward pass |
| **MPS** | Apple's GPU backend for PyTorch (like CUDA for NVIDIA) |
| **McNemar's test** | Checks whether two models' different answers on the same questions are more than luck |

---

## References

- Hinton, Vinyals & Dean (2015). *Distilling the Knowledge in a Neural Network.* — soft targets, temperature, the T² factor
- Hu et al. (2021). *LoRA: Low-Rank Adaptation of Large Language Models.*
- Kim & Rush (2016). *Sequence-Level Knowledge Distillation.* — why SFT on teacher outputs is already a form of distillation
- Models: [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) (student), [Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) (teacher)

## Licence note

The code in this repo is my own. The two models have their own licences: check each model card on Hugging Face before using the model, the generated dataset, or the LoRA weights for anything beyond learning and research.

---

*Built by Harshit Mittal as a hands-on learning project — [itsmittalharshit.github.io](https://itsmittalharshit.github.io)*
