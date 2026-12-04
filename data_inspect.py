import json
from collections import Counter

rows = [json.loads(l) for l in open("data/all.jsonl")]
wrong = [r for r in rows if r["teacher_json"]["category"] != r["spec"]["category"]]

pairs = Counter((r["spec"]["category"], r["teacher_json"]["category"]) for r in wrong)
print("most common confusions (asked for -> teacher said):")
for (asked, said), n in pairs.most_common(10):
    print(f"  {n:3d}  {asked:22s} -> {said}")

for r in wrong[:3]:
    print("\n" + "=" * 60)
    print("ASKED:", r["spec"]["category"], "| TEACHER:", r["teacher_json"]["category"])
    print(r["email"])