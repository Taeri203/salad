"""SALADDataset: QA 기반 학습 데이터셋."""

import json
import os
from typing import Optional

import torch
from torch.utils.data import Dataset

from salad.tokenizer import SALADTokenizer


def load_korquad(max_pairs: Optional[int] = None) -> list[tuple[str, str]]:
    """KorQuAD 1.0 데이터셋에서 (질문, 답변) 쌍을 로드.

    Returns:
        [(question, answer), ...]
    """
    try:
        from datasets import load_dataset
    except ImportError:
        raise ImportError(
            "datasets 패키지가 필요합니다: pip install datasets"
        )

    ds = load_dataset("squad_kor_v1", split="train")
    qa_pairs: list[tuple[str, str]] = []
    for item in ds:
        q = item["question"]
        answers = item["answers"]
        if answers and answers["text"]:
            a = answers["text"][0]
            qa_pairs.append((q, a))
            if max_pairs and len(qa_pairs) >= max_pairs:
                break
    print(f"[KorQuAD] {len(qa_pairs)}쌍 로드 완료")
    return qa_pairs


def load_qa_json(path: str) -> list[tuple[str, str]]:
    """JSON 파일에서 QA 쌍 로드. [{\"question\": ..., \"ideal_answer\": ...}, ...]"""
    with open(path, "r", encoding="utf-8") as f:
        items = json.load(f)
    qa_pairs = [
        (item["question"], item.get("ideal_answer", item.get("answer", "")))
        for item in items
    ]
    print(f"[QA JSON] {path}에서 {len(qa_pairs)}쌍 로드")
    return qa_pairs


class SALADDataset(Dataset):
    """QA 쌍을 Causal LM 형식으로 제공하는 데이터셋.

    full_seq = encode(Q) + [SEP] + encode(A) + [EOS]
    input_ids  = full_seq[:-1]
    target_ids = full_seq[1:]   (질문 구간은 0으로 마스킹)
    """

    def __init__(
        self,
        qa_pairs: list[tuple[str, str]],
        tokenizer: SALADTokenizer,
        max_len: int = 256,
        max_answer_len: int | None = None,
    ) -> None:
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.max_answer_len = max_answer_len
        self.data: list[tuple[list[int], int]] = []

        sep = tokenizer.sep_id
        eos = tokenizer.eos_id

        for q, a in qa_pairs:
            q_ids = tokenizer.encode(q)
            a_ids = tokenizer.encode(a)
            if max_answer_len and len(a_ids) > max_answer_len:
                a_ids = a_ids[:max_answer_len]
            full_seq = q_ids + [sep] + a_ids + [eos]
            if len(full_seq) > max_len:
                full_seq = full_seq[: max_len - 1] + [eos]
            self.data.append((full_seq, len(q_ids)))

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> tuple[list[int], int]:
        return self.data[idx]

    @staticmethod
    def collate_fn(
        batch: list[tuple[list[int], int]],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Causal LM 배치: shifted input/target + 질문 구간 마스킹."""
        seqs, q_lens = zip(*batch)
        max_seq_len = max(len(s) for s in seqs)
        B = len(batch)

        input_ids = torch.zeros(B, max_seq_len - 1, dtype=torch.long)
        target_ids = torch.zeros(B, max_seq_len - 1, dtype=torch.long)

        for i, (seq, q_len) in enumerate(zip(seqs, q_lens)):
            seq_t = torch.tensor(seq)
            L = len(seq) - 1
            input_ids[i, :L] = seq_t[:-1]
            target_ids[i, :L] = seq_t[1:]
            target_ids[i, :q_len] = 0

        return input_ids, target_ids
