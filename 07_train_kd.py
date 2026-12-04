import json, math, random, time
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from common import pick_device
from lora import add_lora, count_params, save_lora
from train_utils import load_jsonl, encode_example, collate, batches, sft_loss, kd_loss

# SFT similar config
MODEL_NAME    = "Qwen/Qwen2.5-1.5B-Instruct"
SEED          = 42
EPOCHS        = 2
MICRO_BATCH   = 1
GRAD_ACCUM    = 4
LR            = 2e-4
WARMUP_FRAC   = 0.1
LORA_R, LORA_ALPHA, LORA_DROPOUT = 16, 32, 0.05
N_VAL         = 40

# Distillation settings
ALPHA         = 0.5      # weight on hard-target CE; (1 - ALPHA) goes to the soft KL
T             = 2.0      
MASK_DISAGREE = False  
CACHE_PATH    = "checkpoints/teacher_topk.pt"
OUT_PATH      = "checkpoints/kd_lora.pt" if not MASK_DISAGREE else "checkpoints/kd_masked_lora.pt"


random.seed(SEED)
torch.manual_seed(SEED)
DEVICE = pick_device()

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
rows = load_jsonl("data/train.jsonl")
val_rows, train_rows = rows[:N_VAL], rows[N_VAL:]        

def encode(r):                                            
    # keeping the id so we can find its teacher data
    ex = encode_example(tokenizer, r["email"], r["target"])
    ex["id"] = r["id"]
    return ex

train = [encode(r) for r in train_rows]
val   = [encode(r) for r in val_rows]

# take from saved top k ids
cache = torch.load(CACHE_PATH)                            
teacher_data = cache["data"]
print(f"teacher cache: {len(teacher_data)} examples, top-{cache['top_k']} from {cache['teacher']}")

model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.bfloat16).to(DEVICE)
add_lora(model, r=LORA_R, alpha=LORA_ALPHA, dropout=LORA_DROPOUT)
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model.config.use_cache = False
count_params(model)

params = [p for p in model.parameters() if p.requires_grad]
optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)

steps_per_epoch = math.ceil(len(train) / (MICRO_BATCH * GRAD_ACCUM))
total_steps = steps_per_epoch * EPOCHS
warmup = max(1, int(WARMUP_FRAC * total_steps))

def lr_factor(step):
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(1, total_steps - warmup)
    return 0.5 * (1 + math.cos(math.pi * progress))

scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
print(f"{steps_per_epoch} steps/epoch, {total_steps} total | ALPHA={ALPHA} T={T} mask={MASK_DISAGREE}")

def to_device(b):
    batch = {k: v.to(DEVICE) for k, v in collate(b, tokenizer.pad_token_id).items()}
    # concatenated teacher top logits in torch batch tensors.
    batch["t_idx"]    = torch.cat([teacher_data[ex["id"]]["idx"] for ex in b]).long().to(DEVICE)
    batch["t_logits"] = torch.cat([teacher_data[ex["id"]]["logits"] for ex in b]).float().to(DEVICE)
    return batch

# addition of KD loss
def compute_losses(batch):                                
    logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
    ce = sft_loss(logits, batch["labels"])
    kd = kd_loss(logits, batch["labels"], batch["t_idx"], batch["t_logits"], T, MASK_DISAGREE)
    return ce, kd

@torch.no_grad()
def evaluate(examples):
    model.eval()
    ce_sum, kd_sum, n = 0.0, 0.0, 0
    for b in batches(examples, MICRO_BATCH, shuffle=False, seed=0):
        ce, kd = compute_losses(to_device(b))
        ce_sum += ce.item() * len(b)
        kd_sum += kd.item() * len(b)
        n += len(b)
    model.train()
    return ce_sum / n, kd_sum / n

ce0, kd0 = evaluate(val)
print(f"BEFORE training | val CE {ce0:.4f} | val KD {kd0:.4f}")   

log, step, t0 = [], 0, time.time()
model.train()
for epoch in range(EPOCHS):
    optimizer.zero_grad()
    run_ce, run_kd, micro = 0.0, 0.0, 0
    for b in batches(train, MICRO_BATCH, shuffle=True, seed=SEED + epoch):   
        ce, kd = compute_losses(to_device(b))
        # blend of kd and sft
        loss = (ALPHA * ce + (1 - ALPHA) * kd) / GRAD_ACCUM                  
        loss.backward()
        run_ce += ce.item() / GRAD_ACCUM
        run_kd += kd.item() / GRAD_ACCUM
        micro += 1

        if micro % GRAD_ACCUM == 0:
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            step += 1
            if DEVICE == "mps":
                torch.mps.empty_cache()
            log.append({"step": step, "ce": run_ce, "kd": run_kd, "lr": scheduler.get_last_lr()[0]})
            if step == 1 or step % 5 == 0:
                gb = torch.mps.driver_allocated_memory() / 1e9 if DEVICE == "mps" else 0
                print(f"ep {epoch} step {step:4d}/{total_steps} | CE {run_ce:.4f} | KD {run_kd:.4f} | "
                      f"lr {scheduler.get_last_lr()[0]:.2e} | {time.time() - t0:.0f}s | {gb:.1f} GB")
            run_ce, run_kd = 0.0, 0.0

    v_ce, v_kd = evaluate(val)
    log.append({"epoch": epoch, "val_ce": v_ce, "val_kd": v_kd})
    print(f"===== epoch {epoch} | val CE {v_ce:.4f} | val KD {v_kd:.4f} =====")

save_lora(model, OUT_PATH)
json.dump(log, open(OUT_PATH.replace("_lora.pt", "_log.json"), "w"), indent=1)
print("saved", OUT_PATH)