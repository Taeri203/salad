import json
import os

data_dir = os.path.dirname(os.path.abspath(__file__))
files = [
    "qa_coding.json",
    "qa_language.json",
    "qa_logic.json",
    "qa_creative.json",
    "qa_daily.json",
    "qa_expert.json",
]

all_qa = []
for f in files:
    path = os.path.join(data_dir, f)
    with open(path, "r", encoding="utf-8") as fp:
        items = json.load(fp)
        print(f"{f}: {len(items)}쌍")
        all_qa.extend(items)

out_path = os.path.join(data_dir, "qa_996.json")
with open(out_path, "w", encoding="utf-8") as fp:
    json.dump(all_qa, fp, ensure_ascii=False, indent=2)

print(f"\n총 {len(all_qa)}쌍 → {out_path}")

topics = {}
for item in all_qa:
    t = item.get("topic", "?")
    topics[t] = topics.get(t, 0) + 1
for t, c in sorted(topics.items()):
    print(f"  {t}: {c}쌍")
