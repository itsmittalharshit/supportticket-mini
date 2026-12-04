import json, math, time
from collections import Counter
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from common import *
from lora import add_lora, load_lora
from train_utils import load_jsonl

MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
LORA_R, LORA_ALPHA, LORA_DROPOUT = 16, 32, 0.05     
MAX_NEW_TOKENS = 160
CONDITIONS = {"zero_shot": None,
              "sft": "checkpoints/sft_lora.pt",
              "kd":  "checkpoints/kd_lora.pt"}
STRUCT = ["category", "urgency", "sentiment", "location"]

DEVICE = pick_device()
tok = AutoTokenizer.from_pretrained(MODEL_NAME)
test = load_jsonl("data/test.jsonl")
for r in test:
    r["ref"] = json.loads(r["target"])           # the teacher's answer = our reference

model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.bfloat16).to(DEVICE)
add_lora(model, r=LORA_R, alpha=LORA_ALPHA, dropout=LORA_DROPOUT)
model.eval()                                     

# original model is similar to have LoRA B = 0
def zero_lora():
    for m in model.modules():
        if hasattr(m, "lora_B"):
            m.lora_B.data.zero_()                


@torch.no_grad()
def predict(email):
    prompt = tok.apply_chat_template(build_messages(email), tokenize=False, add_generation_prompt=True)
    enc = tok(prompt, return_tensors="pt").to(DEVICE)
    t = time.time()
    out = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                         pad_token_id=tok.pad_token_id)
    if DEVICE == "mps":
        torch.mps.synchronize()                  
    new = out[0, enc["input_ids"].shape[1]:]
    return tok.decode(new, skip_special_tokens=True), len(new), time.time() - t


def strict_parse(text):
    try:
        obj = json.loads(text.strip())
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


def schema_ok(d):
    return (d is not None and set(d.keys()) == set(KEYS)
            and d["category"] in CATEGORIES and d["urgency"] in URGENCIES
            and d["sentiment"] in SENTIMENTS
            and (d["location"] is None or isinstance(d["location"], str)))


# checks overlap of words 1 = same, 0.0 = none same
def word_f1(a, b):
    a, b = str(a or "").lower().split(), str(b or "").lower().split()
    if not a or not b:
        return float(a == b)
    same = sum((Counter(a) & Counter(b)).values())
    if same == 0:
        return 0.0
    p, r = same / len(a), same / len(b)
    return 2 * p * r / (p + r)


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs)


# all 3 models on test set
results = {}
for name, path in CONDITIONS.items():
    zero_lora()
    if path:
        load_lora(model, path)
        model.to(DEVICE)
    preds, t0 = [], time.time()
    for i, r in enumerate(test):
        raw, n_tok, secs = predict(r["email"])
        parsed = extract_json(raw)
        preds.append({"id": r["id"], "raw": raw, "parsed": parsed,
                      "strict": strict_parse(raw) is not None, "n_tok": n_tok, "secs": secs})
        if i % 25 == 0:
            print(f"[{name}] {i}/{len(test)}  {time.time() - t0:.0f}s")
    with open(f"data/preds_{name}.jsonl", "w") as f:
        for p in preds:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    results[name] = preds

# Scores
def field_ok(p, r, f):
    return p["parsed"] is not None and p["parsed"].get(f) == r["ref"].get(f)

has_gold = "gold_category" in test[0]
table, correct = {}, {}
for name, preds in results.items():
    pairs = list(zip(preds, test))
    m = {"strict_json":    mean(p["strict"] for p, _ in pairs),
         "lenient_json":   mean(p["parsed"] is not None for p, _ in pairs),
         "schema_ok":      mean(schema_ok(p["parsed"]) for p, _ in pairs),
         "starts_compact": mean(p["raw"].lstrip().startswith('{"') for p, _ in pairs)}
    for f in STRUCT:
        m[f"agree_{f}"] = mean(field_ok(p, r, f) for p, r in pairs)
    all4 = [all(field_ok(p, r, f) for f in STRUCT) for p, r in pairs]
    m["agree_all4"] = mean(all4)
    m["cat_vs_spec"] = mean(p["parsed"] is not None and p["parsed"].get("category") == r["spec"]["category"]
                            for p, r in pairs)
    if has_gold:
        m["cat_vs_gold"] = mean(p["parsed"] is not None and p["parsed"].get("category") == r["gold_category"]
                                for p, r in pairs)
    m["action_f1"] = mean(word_f1((p["parsed"] or {}).get("action_required"), r["ref"]["action_required"])
                          for p, r in pairs)
    m["avg_tokens"] = mean(p["n_tok"] for p, _ in pairs)
    m["tok/s"] = sum(p["n_tok"] for p, _ in pairs) / sum(p["secs"] for p, _ in pairs)
    table[name] = m
    correct[name] = {"category": [field_ok(p, r, "category") for p, r in pairs], "all4": all4}

# The teacher's own limitations
table["teacher"] = {"cat_vs_spec": mean(r["ref"]["category"] == r["spec"]["category"] for r in test)}
if has_gold:
    table["teacher"]["cat_vs_gold"] = mean(r["ref"]["category"] == r["gold_category"] for r in test)

# Results
cols = list(table.keys())
print("\n" + f"{'metric':16s}" + "".join(f"{c:>12s}" for c in cols))
for metric in table["sft"]:
    row = f"{metric:16s}"
    for c in cols:
        v = table[c].get(metric)
        if v is None:
            row += f"{'-':>12s}"
        elif metric in ("avg_tokens", "tok/s"):
            row += f"{v:12.1f}"
        else:
            row += f"{v:12.1%}"
    print(row)

# McNemar test. dilemma of a, b: lists of True/False for the same questions.
def mcnemar(a, b):
    only_a = sum(x and not y for x, y in zip(a, b))
    only_b = sum(y and not x for x, y in zip(a, b))
    n = only_a + only_b
    if n == 0:
        return only_a, only_b, 1.0
    k = min(only_a, only_b)
    p = 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n   # two-sided binomial, fair coin
    return only_a, only_b, min(1.0, p)

print("\nMcNemar (SFT vs KD):")
for key in ["category", "all4"]:
    a, b, p = mcnemar(correct["sft"][key], correct["kd"][key])
    print(f"  {key:9s} SFT-only right: {a:3d} | KD-only right: {b:3d} | p = {p:.3f}")

# why disagree
print("\nCategory disagreements, SFT vs KD (first 5):")
shown = 0
for ps, pk, r in zip(results["sft"], results["kd"], test):
    cs = (ps["parsed"] or {}).get("category")
    ck = (pk["parsed"] or {}).get("category")
    if cs != ck and shown < 5:
        print(f"\n  TEACHER: {r['ref']['category']} | SFT: {cs} | KD: {ck}")
        print("  " + r["email"][:200].replace("\n", " ") + "...")
        shown += 1

json.dump(table, open("checkpoints/results.json", "w"), indent=1)