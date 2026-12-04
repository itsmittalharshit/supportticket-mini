# SupportTicket-Mini
### Supervised Fine-Tuning vs Knowledge Distillation on a 1.5B language model:

I taught a small language model (**Qwen2.5-1.5B-Instruct**) to read messy customer complaint emails and turn them into clean, structured JSON. I trained it in two different ways and compared them fairly:

1. **SFT (Supervised Fine-Tuning)** — the student only sees the correct answers ("hard targets").
2. **KD (Knowledge Distillation)** — the student sees the correct answers **and** the full probability distribution of a bigger teacher model (**Qwen2.5-3B-Instruct**), i.e. *how sure* the teacher was about every possible next token ("soft targets").

The goal was **learning**, not showing off. So there is no PEFT, no Hugging Face `Trainer`, no TRL. I wrote LoRA, the training loop, both loss functions and the evaluation myself, in plain PyTorch. `transformers` is only used to load the model weights and the tokenizer.

Everything ran on a **MacBook Air M4 (256 GB)** using Apple's GPU (MPS).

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

### Step 2 — Making the dataset with the teacher (`02_generate_dataset.py`)

Each example takes two calls to the teacher:
1. **Write (creative, temperature 0.9):** "Write a customer email about *this* problem, in *this* mood, in *this* style." The spec is chosen by us, with categories cycled so the classes are perfectly balanced. Eight writing styles add variety: blunt, rambling, formal, typos, sarcastic, elderly, bullet points, mixed issues.
2. **Label (deterministic, greedy):** "Extract the JSON from this email." This is the teacher's answer, and it's what the students learn to copy.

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

**Full run** (408 examples, 2 epochs, micro-batch 1 × accumulation 4 = effective batch 4, LR 2e-4, 204 steps):

| | Validation loss |
|---|---|
| Before training | 0.5180 |
| After epoch 0 | 0.2589 |
| After epoch 1 | **0.2448** |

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
- At every answer position, I saved its **top 20 token IDs and raw scores**.

```
answer tokens: 22532
top-20 coverage of teacher mass at T=2.0: 95.6%
teacher top-1 == target token: 94.8%
teacher's first-choice token at answer position 0: [('{\n', 448)]
```

- **95.6% coverage:** the top 20 tokens hold almost all of the teacher's probability, so K=20 is enough.
- **94.8% top-1 agreement:** the teacher's favourite next token is our target token almost everywhere. That makes sense, because the targets *are* the teacher's answers.
- **The first choice is always `{\n`.** The teacher doesn't use code fences (good), but it wants indented, multi-line JSON, while my targets are compact one-line JSON (`{"`).

---

### Step 7 — Distillation training (`07_train_kd.py`)

Every other setting is identical to the SFT run.

```
BEFORE training | val CE 0.5180 | val KD 1.5586     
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

*Built by Harshit Mittal as a hands-on learning project — [itsmittalharshit.github.io](https://itsmittalharshit.github.io)*
