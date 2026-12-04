import json, random
from collections import Counter
from common import *

random.seed(42)
rows = [json.loads(line) for line in open("data/all.jsonl")]

# finding all valid answers
valid = [r for r in rows
         if r["teacher_json"] is not None and r["teacher_json"].get("category") in CATEGORIES]
print(f"{len(rows)} generated, {len(valid)} valid ({len(valid)/len(rows):.0%})")

# Setting ceiling accuracy of teacher
for key in ["category", "urgency", "sentiment"]:
    acc = sum(r["teacher_json"].get(key) == r["spec"][key] for r in valid) / len(valid)
    print(f"teacher {key:9s} accuracy vs ground truth: {acc:.1%}")

# new cleaner json format for output
for r in valid:
    r["target"] = canonical(r["teacher_json"])


# test and train shuffle
random.shuffle(valid)
n_test = int(0.2 * len(valid))
test, train = valid[:n_test], valid[n_test:]

for name, split in [("train", train), ("test", test)]:
    with open(f"data/{name}.jsonl", "w") as f:
        for r in split:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(name, len(split), Counter(r["spec"]["category"] for r in split))