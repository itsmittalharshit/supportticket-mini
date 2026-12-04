import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from common import pick_device, build_messages
from lora import add_lora, count_params

MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
DEVICE = pick_device()

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.bfloat16).to(DEVICE)
model.eval()

prompt = tokenizer.apply_chat_template(build_messages("My bill is wrong."),
                                       tokenize=False, add_generation_prompt=True)
enc = tokenizer(prompt, return_tensors="pt").to(DEVICE)

with torch.no_grad():
    before = model(**enc).logits.float()

# A 4 tests to verify LoRA are taken,

# 1. Parameter count: total vs trainable
add_lora(model, r=16, alpha=32)
model.to(DEVICE)
n = count_params(model)
# Per layer parameters:
# q: 16*(1536+1536)=49,152  : r x B + r x A
# k: 16*(1536+256)=28,672 : Qwenn follows Grouped Query Attention so less
# v: 28,672                 
# o: 49,152        
# Total per layer : 155,648
# for all 28 layers = 4,358,144
assert n == 4_358_144, n
print(model.model.layers[0].self_attn)  

# 2. B = 0, so the model must behave EXACTLY as before
with torch.no_grad():
    after = model(**enc).logits.float()
print("max diff with B=0:", (after - before).abs().max().item())

# 3. the LoRA path is actually connected
with torch.no_grad():
    for m in model.modules():
        if hasattr(m, "lora_B"):
            # slight change in B to see change
            m.lora_B.normal_(std=0.01)      
    changed = model(**enc).logits.float()
    print("max diff with random B:", (changed - before).abs().max().item())   
    for m in model.modules():
        if hasattr(m, "lora_B"):
            # putting it back to normal
            m.lora_B.zero_()                  

# 4. check difference should only be in LoRA not base layer
model.train()
out = model(**enc)
loss = out.logits.float().mean()              # a dummy loss, just to call backward()
loss.backward()
lora_layer = model.model.layers[0].self_attn.q_proj
print("base weight grad:", lora_layer.base.weight.grad)  # be false             
print("lora_A grad is set:", lora_layer.lora_A.grad is not None)    # be true  
print("lora_B grad is set:", lora_layer.lora_B.grad is not None)   # be true   