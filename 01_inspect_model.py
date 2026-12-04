import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from common import pick_device, build_messages

MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
DEVICE = pick_device()
DTYPE = torch.bfloat16

# This is where will see how tokens are being formed in this.
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

text = "My internet has been dead since Tuesday in Seattle."
ids = tokenizer(text)["input_ids"]
print("ids:   ", ids)
print("pieces:", [tokenizer.decode([i]) for i in ids])
print("tokenizer vocab size:", len(tokenizer))

# This is where we see both user and system prompt feed.
messages = build_messages("Hello, my bill is wrong.")
prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
print("\n----- RAW PROMPT THE MODEL SEES -----\n" + prompt)


# Parameter story of Model
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=DTYPE).to(DEVICE)
model.eval()
print(model)

n_params = sum(p.numel() for p in model.parameters())
print(f"\nparameters: {n_params/1e9:.2f} B  (~{n_params*2/1e9:.1f} GB in bf16)")
cfg = model.config
print("layers:", cfg.num_hidden_layers, "| hidden size:", cfg.hidden_size,
      "| query heads:", cfg.num_attention_heads, "| key/value heads:", cfg.num_key_value_heads,
      "| config vocab:", cfg.vocab_size)


# Raw output of Models.
enc = tokenizer(prompt, return_tensors="pt").to(DEVICE)
with torch.no_grad():
    out = model(**enc)
print("\nlogits shape:", tuple(out.logits.shape))

# Output after Softmax and Temperature.
last = out.logits[0, -1].float()
for T in [0.5, 1.0, 2.0, 4.0]:
    probs = torch.softmax(last / T, dim=-1)
    top = torch.topk(probs, 5)
    pairs = [(repr(tokenizer.decode([int(i)])), round(p.item(), 3))
             for p, i in zip(top.values, top.indices)]
    print(f"T={T}: {pairs}")


# SLOW manual creation to view
ids = enc["input_ids"]
for _ in range(20):
    with torch.no_grad():
        logits = model(input_ids=ids).logits     
    next_id = logits[0, -1].argmax().view(1, 1)  
    ids = torch.cat([ids, next_id], dim=1)       
    if next_id.item() == tokenizer.eos_token_id: 
        break
print("\nmanual greedy:", tokenizer.decode(ids[0, enc["input_ids"].shape[1]:]))

# Full Process show.
ticket = ("Hey team, my internet has been completely dead since Tuesday morning in the "
          "downtown Seattle area. I'm paying for the gigabit plan and I work from home, "
          "this is costing me money! Please fix this ASAP or I'm switching providers.")
p = tokenizer.apply_chat_template(build_messages(ticket), tokenize=False, add_generation_prompt=True)
enc = tokenizer(p, return_tensors="pt").to(DEVICE)
with torch.no_grad():
    out_ids = model.generate(**enc, max_new_tokens=150, do_sample=False)
print("\nzero-shot student:\n", tokenizer.decode(out_ids[0, enc["input_ids"].shape[1]:],
                                                 skip_special_tokens=True))