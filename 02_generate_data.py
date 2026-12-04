import json, os, random
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM
from common import *

TEACHER    = "Qwen/Qwen2.5-3B-Instruct"
N_EXAMPLES = 560
OUT_PATH   = "data/all.jsonl"
SEED       = 42

random.seed(SEED)
torch.manual_seed(SEED)
DEVICE = pick_device()

# style choices to make diverse data GEMINI built
STYLES = ["very short and blunt", "long and rambling", "polite and formal",
          "all lowercase with typos", "sarcastic", "an elderly customer unsure about technology",
          "written as bullet points", "mentions a minor second issue but one main problem"]

def make_spec(i):
    return {"category":  CATEGORIES[i % len(CATEGORIES)],
            "urgency":   random.choice(URGENCIES),
            "sentiment": random.choice(SENTIMENTS),
            "location":  random.choice(LOCATIONS + [None] * 3),   # ~27% mention no location
            "style":     random.choice(STYLES)}

# prompt for email write.
def writer_prompt(s):
    loc = s["location"] or "do NOT mention any location"
    return (f"Write a realistic customer email to an internet service provider.\n"
            f"Main problem: {s['category']}\nCustomer mood: {s['sentiment']}\n"
            f"Urgency of the situation: {s['urgency']}\nCustomer location: {loc}\n"
            f"Writing style: {s['style']}\n"
            f"Rules: 40-150 words. Email body only, no subject line, no placeholders like [Name]. "
            f"Do not literally say the category name; describe the situation naturally.")

tokenizer = AutoTokenizer.from_pretrained(TEACHER)
model = AutoModelForCausalLM.from_pretrained(TEACHER, dtype=torch.bfloat16).to(DEVICE).eval()

@torch.no_grad()
def chat(messages, max_new_tokens, temperature):
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    enc = tokenizer(prompt, return_tensors="pt").to(DEVICE)
    if temperature > 0:   # for email
        gen = dict(do_sample=True, temperature=temperature, top_p=0.95)
    else:                 # for json file
        gen = dict(do_sample=False)
    out = model.generate(**enc, max_new_tokens=max_new_tokens,
                         pad_token_id=tokenizer.eos_token_id, **gen)
    return tokenizer.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()

# already built specs so no mixup
specs = [make_spec(i) for i in range(N_EXAMPLES)]

# easily resume run.
done = sum(1 for _ in open(OUT_PATH)) if os.path.exists(OUT_PATH) else 0
print(f"already have {done}, generating {N_EXAMPLES - done} more")

# run
with open(OUT_PATH, "a") as f:
    for i in tqdm(range(done, N_EXAMPLES)):
        spec  = specs[i]
        # for mail
        email = chat([{"role": "user", "content": writer_prompt(spec)}], 250, 0.9) 
        # for json
        raw   = chat(build_messages(email), 200, 0.0)                                
        rec = {"id": i, "spec": spec, "email": email,
               "teacher_raw": raw, "teacher_json": extract_json(raw)}
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()