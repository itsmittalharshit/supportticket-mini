import json, math, random, time
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
from common import pick_device
from lora import add_lora, count_params, save_lora
from train_utils import load_jsonl, encode_example, collate, batches, sft_loss

# Model Configs to be same in all 3 studies
MODEL_NAME    = "Qwen/Qwen2.5-1.5B-Instruct"
SEED          = 42
EPOCHS        = 2
MICRO_BATCH   = 1        # samples per pass (changed 2 -> 1)
GRAD_ACCUM    = 4        # effective batch = 2 x 4 = 8
LR            = 2e-4
WARMUP_FRAC   = 0.1
LORA_R, LORA_ALPHA, LORA_DROPOUT = 16, 32, 0.05
N_VAL         = 40       # Validation set
DEBUG_OVERFIT = False     # checked for True as well
OUT_PATH      = "checkpoints/sft_lora.pt"


random.seed(SEED)
torch.manual_seed(SEED)
DEVICE = pick_device()

# Data Set
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
rows = load_jsonl("data/train.jsonl")
val_rows, train_rows = rows[:N_VAL], rows[N_VAL:]
train = [encode_example(tokenizer, r["email"], r["target"]) for r in train_rows]
val   = [encode_example(tokenizer, r["email"], r["target"]) for r in val_rows]

lens = [len(e["input_ids"]) for e in train]
print(f"train {len(train)} | val {len(val)} | tokens/example min {min(lens)} "
      f"mean {sum(lens)/len(lens):.0f} max {max(lens)}")

# SANITY CHECK: decode exactly what the model will be graded on.
ex = train[0]
graded = [t for t, l in zip(ex["input_ids"], ex["labels"]) if l != -100]
print("GRADED PART:", repr(tokenizer.decode(graded)))   

# train on one batch 40 times so check model can learn it (should learn)
if DEBUG_OVERFIT:
    train, EPOCHS, GRAD_ACCUM = train[:MICRO_BATCH], 40, 1

# Model
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.bfloat16).to(DEVICE)
add_lora(model, r=LORA_R, alpha=LORA_ALPHA, dropout=LORA_DROPOUT)
# change 1 for fast
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model.config.use_cache = False 
count_params(model)

params = [p for p in model.parameters() if p.requires_grad]   # only the LoRA A and B matrices
optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)

# LR rate: linear warm up and cosine degrade to 0.
steps_per_epoch = math.ceil(len(train) / (MICRO_BATCH * GRAD_ACCUM))
total_steps = steps_per_epoch * EPOCHS
warmup = max(1, int(WARMUP_FRAC * total_steps))

def lr_factor(step):                       # multiplies LR at each optimizer step
    if step < warmup:
        return (step + 1) / warmup         # 0 -> 1 : don't shock the fresh B matrices
    progress = (step - warmup) / max(1, total_steps - warmup)
    return 0.5 * (1 + math.cos(math.pi * progress))    # 1 -> 0 smoothly

scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
print(f"{steps_per_epoch} optimizer steps/epoch, {total_steps} total, {warmup} warm-up")

def to_device(b):
    return {k: v.to(DEVICE) for k, v in collate(b, tokenizer.pad_token_id).items()}

@torch.no_grad()
def evaluate(examples):
    model.eval()                           
    total, n = 0.0, 0
    for b in batches(examples, MICRO_BATCH, shuffle=False, seed=0):
        batch = to_device(b)
        logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
        total += sft_loss(logits, batch["labels"]).item() * len(b)
        n += len(b)
    model.train()
    return total / n

# Compare self vs library loss func
batch = to_device(train[:MICRO_BATCH])
with torch.no_grad():
    lg = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
    mine = sft_loss(lg, batch["labels"]).item()
    ref = F.cross_entropy(lg[:, :-1].float().reshape(-1, lg.size(-1)),
                          batch["labels"][:, 1:].reshape(-1), ignore_index=-100).item()
print(f"loss check: mine {mine:.5f} vs torch {ref:.5f}")   # must match

if not DEBUG_OVERFIT:
    print(f"val loss BEFORE training: {evaluate(val):.4f}")

# Training
log, step, t0 = [], 0, time.time()
model.train()
for epoch in range(EPOCHS):
    optimizer.zero_grad()
    running, micro = 0.0, 0
    for b in batches(train, MICRO_BATCH, shuffle=True, seed=SEED + epoch):
        batch = to_device(b)
        logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
        loss = sft_loss(logits, batch["labels"]) / GRAD_ACCUM   
        loss.backward()                                         
        running += loss.item()
        micro += 1

        if micro % GRAD_ACCUM == 0:
            torch.nn.utils.clip_grad_norm_(params, 1.0)   # cap rare huge gradients
            optimizer.step()                              # W <- W - lr * (Adam-adjusted grad)
            scheduler.step()
            optimizer.zero_grad()                         # reset for the next accumulation
            step += 1
            log.append({"step": step, "loss": running, "lr": scheduler.get_last_lr()[0]})
            if step == 1 or step % 5 == 0:
                if DEVICE == "mps":
                    torch.mps.empty_cache()                   # give unused cached GPU memory back to macOS
                if step == 1 or step % 5 == 0:
                    gb = torch.mps.driver_allocated_memory() / 1e9 if DEVICE == "mps" else 0
                    print(f"ep {epoch} step {step:4d}/{total_steps} | loss {running:.4f} | "
                        f"lr {scheduler.get_last_lr()[0]:.2e} | {time.time() - t0:.0f}s | GPU mem {gb:.1f} GB")
            running = 0.0

    if not DEBUG_OVERFIT:
        v = evaluate(val)
        log.append({"epoch": epoch, "val_loss": v})
        print(f"===== epoch {epoch} done | val loss {v:.4f} =====")

if not DEBUG_OVERFIT:
    save_lora(model, OUT_PATH)
    json.dump(log, open("checkpoints/sft_log.json", "w"), indent=1)
    print("saved", OUT_PATH)