"""SALADTokenizer: NFD/NFC 기반 최소단위 토크나이저 (~167 vocab)."""

import unicodedata
from typing import Optional

import torch


class SALADTokenizer:
    """한글 자모 + ASCII 기반 최소단위 토크나이저.

    NFD 분해로 한글을 초성/중성/종성으로 분리하고,
    NFC 복원으로 무손실 왕복을 보장한다.
    """

    SPECIAL_TOKENS = {
        "[PAD]": 0,
        "[UNK]": 1,
        "[BOS]": 2,
        "[EOS]": 3,
        "[MASK]": 4,
        "[SEP]": 5,
    }

    def __init__(self) -> None:
        self._char2id: dict[str, int] = {}
        self._id2char: dict[int, str] = {}
        self._build_vocab()

    def _build_vocab(self) -> None:
        idx = 0

        for token, tid in self.SPECIAL_TOKENS.items():
            self._char2id[token] = tid
            self._id2char[tid] = token
            idx = max(idx, tid + 1)

        for code in range(0x1100, 0x1113):  # 초성 19개
            ch = chr(code)
            self._char2id[ch] = idx
            self._id2char[idx] = ch
            idx += 1

        for code in range(0x1161, 0x1176):  # 중성 21개
            ch = chr(code)
            self._char2id[ch] = idx
            self._id2char[idx] = ch
            idx += 1

        for code in range(0x11A8, 0x11C3):  # 종성 27개
            ch = chr(code)
            self._char2id[ch] = idx
            self._id2char[idx] = ch
            idx += 1

        for code in range(32, 127):  # ASCII 95개
            ch = chr(code)
            self._char2id[ch] = idx
            self._id2char[idx] = ch
            idx += 1

        self._vocab_size = idx

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    @property
    def pad_id(self) -> int:
        return self.SPECIAL_TOKENS["[PAD]"]

    @property
    def bos_id(self) -> int:
        return self.SPECIAL_TOKENS["[BOS]"]

    @property
    def eos_id(self) -> int:
        return self.SPECIAL_TOKENS["[EOS]"]

    @property
    def sep_id(self) -> int:
        return self.SPECIAL_TOKENS["[SEP]"]

    def encode(self, text: str) -> list[int]:
        """텍스트를 토큰 ID 리스트로 변환 (NFD 분해)."""
        nfd = unicodedata.normalize("NFD", text)
        ids: list[int] = []
        for ch in nfd:
            ids.append(self._char2id.get(ch, self.SPECIAL_TOKENS["[UNK]"]))
        return ids

    def decode(self, ids: list[int]) -> str:
        """토큰 ID 리스트를 텍스트로 복원 (NFC 합성)."""
        skip = {
            self.SPECIAL_TOKENS["[PAD]"],
            self.SPECIAL_TOKENS["[BOS]"],
            self.SPECIAL_TOKENS["[EOS]"],
            self.SPECIAL_TOKENS["[MASK]"],
        }
        chars: list[str] = []
        for tid in ids:
            if tid in skip:
                continue
            ch = self._id2char.get(tid, "")
            chars.append(ch)
        return unicodedata.normalize("NFC", "".join(chars))

    def encode_batch(
        self, texts: list[str], max_len: Optional[int] = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """배치 인코딩 (패딩 + attention_mask 반환)."""
        encoded = [self.encode(t) for t in texts]

        if max_len is None:
            max_len = max(len(e) for e in encoded)

        batch_ids = torch.full((len(texts), max_len), self.pad_id, dtype=torch.long)
        attention_mask = torch.zeros(len(texts), max_len, dtype=torch.long)

        for i, ids in enumerate(encoded):
            length = min(len(ids), max_len)
            batch_ids[i, :length] = torch.tensor(ids[:length])
            attention_mask[i, :length] = 1

        return batch_ids, attention_mask
