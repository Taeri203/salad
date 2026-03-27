"""데이터셋 병합: KorQuAD + QA 996 + 커리큘럼."""

import json
import random
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")


def merge():
    with open("data/qa_996.json", encoding="utf-8") as f:
        qa_raw = json.load(f)
    qa = [
        {"question": d["question"], "answer": d.get("ideal_answer", d.get("answer", ""))}
        for d in qa_raw
    ]

    with open("data/korean_curriculum.json", encoding="utf-8") as f:
        curriculum = json.load(f)

    with open("data/qa_korquad.json", encoding="utf-8") as f:
        korquad = json.load(f)

    # KorQuAD 1 : 기존QA 1 : 커리큘럼 2
    merged = korquad + qa * 1 + curriculum * 2
    random.seed(42)
    random.shuffle(merged)

    out_path = "data/qa_merged.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(merged, f, ensure_ascii=False, indent=2)

    print(f"KorQuAD:    {len(korquad)}쌍")
    print(f"QA 996:     {len(qa)}쌍 x 1 = {len(qa)}쌍")
    print(f"커리큘럼:   {len(curriculum)}쌍 x 2 = {len(curriculum) * 2}쌍")
    print(f"총 {len(merged)}쌍 병합 완료")
    print(f"저장: {out_path}")


if __name__ == "__main__":
    merge()
