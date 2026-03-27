"""SALAD 게이트 학습 → iter>1 품질 검증.

1) Qwen3-0.6B 로드 + SALAD inject (max_iter=3, damping=0.5)
2) qa_996.json에서 20개 QA로 게이트 학습 (5 epochs)
3) 학습 전/후 동일 질문으로 출력 비교
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")

import json
import time
import torch
from torch.utils.data import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from salad_kit import SALADInjector
from salad_kit.trainer import train_gates

MODEL = "Qwen/Qwen3-0.6B"
DATA_PATH = "data/qa_996.json"
N_TRAIN = 20
EPOCHS = 5
MAX_ITER = 3
DAMPING = 0.5

TEST_QUESTIONS = [
    "지구는 왜 둥근가요?",
    "파이썬에서 리스트를 역순으로 정렬하려면?",
    "사랑이란 무엇인가요?",
]

GEN_KW = dict(
    max_new_tokens=150,
    do_sample=True,
    temperature=0.6,
    top_k=20,
    top_p=0.95,
    repetition_penalty=1.5,
)


class QATokenDataset(Dataset):
    """Tokenize QA pairs into chat-template format."""

    def __init__(self, qa_pairs: list[dict], tokenizer, max_len: int = 128):
        self.samples: list[dict[str, torch.Tensor]] = []
        for qa in qa_pairs:
            msgs = [
                {"role": "user", "content": qa["question"]},
                {"role": "assistant", "content": qa["ideal_answer"]},
            ]
            text = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=False,
            )
            enc = tokenizer(
                text, return_tensors="pt", max_length=max_len,
                truncation=True, padding="max_length",
            )
            self.samples.append({
                "input_ids": enc["input_ids"].squeeze(0),
                "attention_mask": enc["attention_mask"].squeeze(0),
            })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def make_input(tokenizer, q: str, device: str):
    msgs = [{"role": "user", "content": q}]
    text = tokenizer.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    return tokenizer(text, return_tensors="pt").to(device)


def diagnose(label: str, model, tokenizer):
    dev = str(next(model.parameters()).device)
    print(f"\n{'=' * 60}", flush=True)
    print(f"  {label}", flush=True)
    print(f"{'=' * 60}", flush=True)
    model.eval()
    for q in TEST_QUESTIONS:
        inp = make_input(tokenizer, q, dev)
        in_len = inp["input_ids"].shape[1]
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model.generate(**inp, **GEN_KW)
        elapsed = time.perf_counter() - t0
        n_tok = out.shape[1] - in_len
        answer = tokenizer.decode(out[0][in_len:], skip_special_tokens=True).strip()
        tps = n_tok / elapsed if elapsed > 0 else 0
        score = getattr(model, "_salad_last_convergence_score", None)
        m_iter = getattr(model, "_salad_last_mean_iter", None)
        print(f"\nQ: {q}", flush=True)
        print(
            f"  {n_tok}tok | {elapsed:.1f}s | {tps:.1f}tok/s"
            f" | score={score:.4f} iter={m_iter:.2f}",
            flush=True,
        )
        print(f"  {answer[:350]}", flush=True)


def main():
    print(f"모델: {MODEL} (fp16)", flush=True)
    print(f"게이트 학습: {N_TRAIN}개 QA, {EPOCHS} epochs", flush=True)
    print(f"SALAD: max_iter={MAX_ITER}, damping={DAMPING}\n", flush=True)

    # 로드
    print("모델 로딩...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.float16, trust_remote_code=True,
    )

    print("SALAD inject (max_iter=3)...", flush=True)
    model = SALADInjector.inject(
        model, max_iter=MAX_ITER, convergence_threshold=0.10,
        damping=DAMPING, recursive=False, precision="fp16", device="cuda",
    )

    # 학습 전 진단
    diagnose("학습 전 (iter=3, 게이트 미학습)", model, tokenizer)

    # 데이터셋
    print("\n\n데이터셋 준비...", flush=True)
    with open(DATA_PATH, encoding="utf-8") as f:
        qa_all = json.load(f)
    qa_train = qa_all[:N_TRAIN]
    dataset = QATokenDataset(qa_train, tokenizer, max_len=128)
    print(f"  {len(dataset)}개 샘플 토큰화 완료", flush=True)

    # 게이트 파라미터 수 확인
    n_gate = sum(
        p.numel() for n, p in model.named_parameters() if ".gate." in n
    )
    print(f"  게이트 파라미터 수: {n_gate}", flush=True)

    # 학습
    print(f"\n게이트 학습 시작 ({EPOCHS} epochs)...", flush=True)
    t_train = time.perf_counter()

    def log_fn(epoch, step, d):
        print(
            f"  E{epoch+1} S{step:2d} | "
            f"loss={d['loss']:.4f} "
            f"lm={d['lm_loss']:.4f} "
            f"conv={d['conv_loss']:.4f} "
            f"score={d['conv_score']:.4f} "
            f"iter={d['mean_iter']:.2f}",
            flush=True,
        )

    result = train_gates(
        model, dataset,
        epochs=EPOCHS,
        lr=1e-3,
        batch_size=4,
        lm_weight=1.0,
        conv_weight=0.1,
        log_fn=log_fn,
    )
    train_time = time.perf_counter() - t_train
    print(f"\n학습 완료 ({train_time:.1f}s)", flush=True)
    print(f"  최종: {result}", flush=True)

    # 학습된 게이트 파라미터 확인
    print("\n학습된 게이트 파라미터:", flush=True)
    for name, param in model.named_parameters():
        if ".gate." in name:
            print(f"  {name}: {param.data.item():.6f}", flush=True)

    # 학습 후 진단
    diagnose("학습 후 (iter=3, 게이트 학습됨)", model, tokenizer)

    if torch.cuda.is_available():
        peak = torch.cuda.max_memory_allocated() / 1024**2
        print(f"\nPeak VRAM: {peak:.0f} MB", flush=True)


if __name__ == "__main__":
    main()
