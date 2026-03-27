"""KorQuAD 1.0에서 QA 쌍을 추출하여 JSON으로 저장."""

import json
import sys

sys.stdout.reconfigure(encoding="utf-8")

from datasets import load_dataset


def main():
    print("KorQuAD 1.0 로딩 중...")
    ds = load_dataset("squad_kor_v1", split="train")

    qa_pairs = []
    for item in ds:
        q = item["question"].strip()
        answers = item["answers"]
        if answers and answers["text"]:
            a = answers["text"][0].strip()
            if q and a:
                qa_pairs.append({"question": q, "answer": a})

    out_path = "data/qa_korquad.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(qa_pairs, f, ensure_ascii=False, indent=2)

    print(f"KorQuAD 추출 완료: {len(qa_pairs)}쌍")
    print(f"저장: {out_path}")

    avg_q = sum(len(p["question"]) for p in qa_pairs) / len(qa_pairs)
    avg_a = sum(len(p["answer"]) for p in qa_pairs) / len(qa_pairs)
    print(f"평균 질문 길이: {avg_q:.1f}자, 평균 답변 길이: {avg_a:.1f}자")


if __name__ == "__main__":
    main()
