import math
import torch
import torch.nn as nn

# This is Low Ranked Adaptation only add little changes in last linear layer
class LoRALinear(nn.Module):

    def __init__(self, base: nn.Linear, r: int = 16, alpha: int = 32, dropout: float = 0.05):
        super().__init__()
        # OG layer kept
        self.base = base                                  
        for p in self.base.parameters():
            p.requires_grad = False                       

        # scaling
        self.scaling = alpha / r                          
        dev = base.weight.device

        # param initial A = kaiming random value, B = 0
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))   
        self.dropout = nn.Dropout(dropout)                

    def forward(self, x):
        # Wx
        out = self.base(x)     
        # change                           
        x32 = self.dropout(x).to(torch.float32)
        update = (x32 @ self.lora_A.T) @ self.lora_B.T    
        # addition
        return out + (update * self.scaling).to(out.dtype)

# attention layers: query, key, value and output
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj")       


# replace all attention linear layers with LoRA layers
def add_lora(model, r=16, alpha=32, dropout=0.05, targets=TARGETS):
    for p in model.parameters():
        p.requires_grad = False

    for parent in list(model.modules()):
        for child_name, child in list(parent.named_children()):
            if child_name in targets and isinstance(child, nn.Linear):
                setattr(parent, child_name, LoRALinear(child, r, alpha, dropout))
    return model

# compare total vs train layers
def count_params(model):
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"trainable: {trainable:,} / {total:,}  ({100 * trainable / total:.3f}%)")
    return trainable

# only save LoRA weights
def save_lora(model, path):
    sd = {k: v.detach().cpu() for k, v in model.state_dict().items() if "lora_" in k}
    torch.save(sd, path)

# to make path for LoRA weights
def load_lora(model, path):
    sd = torch.load(path, map_location="cpu")
    result = model.load_state_dict(sd, strict=False)   
    assert not result.unexpected_keys, result.unexpected_keys