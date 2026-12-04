import json
import random
import torch
from common import build_messages

# path calling
def load_jsonl(path):
    return [json.loads(line) for line in open(path)]

# seperating prompt as [system prompt + email][json][EOS]
# -100 to ignore learning to create email
def encode_example(tokenizer, email, target):
    prompt = tokenizer.apply_chat_template(build_messages(email), tokenize=False,
                                           add_generation_prompt=True)

    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(target + tokenizer.eos_token, add_special_tokens=False)["input_ids"]
    return {"input_ids": prompt_ids + answer_ids,
            "labels":    [-100] * len(prompt_ids) + answer_ids} 

# gave all emails same size, padding added
# asked to ignore and not learn padding
def collate(batch, pad_id):
    max_len = max(len(ex["input_ids"]) for ex in batch)
    # change 2 for fast
    max_len = ((max_len + 63) // 64) * 64 
    ids, labels, mask = [], [], []
    for ex in batch:
        n_pad = max_len - len(ex["input_ids"])
        ids.append(ex["input_ids"] + [pad_id] * n_pad)
        labels.append(ex["labels"] + [-100] * n_pad)              
        mask.append([1] * len(ex["input_ids"]) + [0] * n_pad)      
    return {"input_ids": torch.tensor(ids),
            "labels": torch.tensor(labels),
            "attention_mask": torch.tensor(mask)}

# shuffling and batch creation
def batches(examples, batch_size, shuffle, seed):
    idx = list(range(len(examples)))
    if shuffle:
        random.Random(seed).shuffle(idx)        
    for i in range(0, len(idx), batch_size):
        yield [examples[j] for j in idx[i:i + batch_size]]

# SFT Loss Function
def sft_loss(logits, labels):
    # it grades t position by result t+1
    logits = logits[:, :-1, :]           
    labels = labels[:, 1:]               
    keep = labels != -100                

    # cross entropy function
    picked = logits[keep].float()        # [B, T, Vocab] -> [N, Vocab]
    target = labels[keep]                # correct [N] positions

    # Function Maths
    logp = torch.log_softmax(picked, dim=-1)                   
    nll = -logp.gather(1, target.unsqueeze(1)).squeeze(1)      
    return nll.mean()

# KD Loss
def kd_loss(student_logits, labels, t_idx, t_logits, T, mask_disagree=False):
    # (teacher || student) on the teacher's top-k tokens.
    # t_idx: teacher top-k token IDs 
    # t_logits: teacher raw scores for those tokens
    logits = student_logits[:, :-1, :]
    labels = labels[:, 1:]
    keep = labels != -100                                 
    s = logits[keep].float()                              
    assert s.shape[0] == t_idx.shape[0], "student/teacher positions misaligned"

    s_logp = torch.log_softmax(s / T, dim=-1).gather(1, t_idx)    
    t_logp = torch.log_softmax(t_logits / T, dim=-1)              
    kl = (t_logp.exp() * (t_logp - s_logp)).sum(-1)               

    if mask_disagree:                                     
        agree = t_idx[:, 0] == labels[keep]               
        kl = kl[agree]
        if kl.numel() == 0:
            return s.sum() * 0.0                          
    return kl.mean() * T * T