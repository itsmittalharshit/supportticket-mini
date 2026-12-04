from collections import Counter
import time
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from common import pick_device
from train_utils import load_jsonl, encode_example

STUDENT = "Qwen/Qwen2.5-1.5B-Instruct"   
TEACHER = "Qwen/Qwen2.5-3B-Instruct"     
TOP_K   = 20
T_CHECK = 2.0                            
OUT     = "checkpoints/teacher_topk.pt"

# as both model has same vocab using student tokenizer
DEVICE = pick_device()
tok = AutoTokenizer.from_pretrained(STUDENT)
teacher = AutoModelForCausalLM.from_pretrained(TEACHER, dtype=torch.bfloat16).to(DEVICE).eval()
print("teacher config vocab:", teacher.config.vocab_size, "| real tokens:", len(tok))

rows = load_jsonl("data/train.jsonl")    
cache = {}
coverage_sum, agree, total = 0.0, 0, 0
first_choice = Counter()                 
t0 = time.time()

for n, r in enumerate(rows):
    # same structure as SFT
    ex = encode_example(tok, r["email"], r["target"])          
    ids = torch.tensor([ex["input_ids"]], device=DEVICE)
    labels = torch.tensor(ex["labels"])

    with torch.no_grad():
        logits = teacher(input_ids=ids).logits[0, :-1].float()   

    keep = labels[1:] != -100            
    picked = logits[keep.to(DEVICE)]     # [N, V]  teacher scores at the N answer positions
    target = labels[1:][keep]            # [N]     the tokens actually in our training target

    top_vals, top_idx = picked.topk(TOP_K, dim=-1)               # all extracted but top 20 considered
    assert top_idx.max().item() < len(tok)                      

    # Diagnostic 1: how much of the teacher's T=2 probability mass do the top-20 tokens hold?
    probs_T = torch.softmax(picked / T_CHECK, dim=-1)
    coverage_sum += probs_T.gather(1, top_idx).sum().item()

    # Diagnostic 2: how often is the teacher's #1 token the same as our target token?
    agree += (top_idx[:, 0].cpu() == target).sum().item()
    total += len(target)
    first_choice[repr(tok.decode([top_idx[0, 0].item()]))] += 1

    cache[r["id"]] = {"idx": top_idx.cpu().to(torch.int32),      # int32 / fp16 to keep the file small
                      "logits": top_vals.cpu().to(torch.float16)}

    if n % 50 == 0:
        print(f"{n}/{len(rows)}  {time.time() - t0:.0f}s")

torch.save({"teacher": TEACHER, "top_k": TOP_K, "data": cache}, OUT)
print(f"\nsaved {len(cache)} examples -> {OUT}")
print(f"answer tokens: {total}")
print(f"top-{TOP_K} coverage of teacher mass at T={T_CHECK}: {coverage_sum / total:.1%}")
print(f"teacher top-1 == target token: {agree / total:.1%}")
print("teacher's first-choice token at answer position 0:", first_choice.most_common(5))