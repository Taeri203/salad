"""CLI 진입점: python -m salad.train"""

import argparse
import json
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch

from salad.model import SALADModel
from training.trainer import Trainer
from training.dataset import load_korquad, load_qa_json


def main() -> None:
    parser = argparse.ArgumentParser(description="SALAD v3.0 Training")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--num_layers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--data", type=str, default=None, help="학습 데이터 경로 (JSON)")
    parser.add_argument("--checkpoint", "--ckpt", type=str, default=None,
                        help="체크포인트 경로")
    parser.add_argument("--korquad", type=str, default="false",
                        help="KorQuAD 데이터 병합 여부 (true/false)")
    parser.add_argument("--korquad_max", type=int, default=None,
                        help="KorQuAD 최대 로드 수")
    parser.add_argument("--max_len", type=int, default=256,
                        help="시퀀스 최대 길이")
    parser.add_argument("--max_answer_len", type=int, default=None,
                        help="답변 최대 토큰 수 (None이면 제한 없음)")
    parser.add_argument("--run_name", type=str, default=None,
                        help="실행 이름 (체크포인트 파일명에 사용, 미지정시 자동 생성)")
    args = parser.parse_args()

    use_korquad = args.korquad.lower() in ("true", "1", "yes")

    if args.device == "cuda" and not torch.cuda.is_available():
        print("CUDA 사용 불가, CPU로 전환")
        args.device = "cpu"

    model = SALADModel(
        hidden=args.hidden,
        heads=args.heads,
        num_layers=args.num_layers,
    )
    print(f"SALAD v3.0 | params: {model.param_count()} | device: {args.device}")

    trainer = Trainer(model, device=args.device, lr=args.lr)

    if args.checkpoint and args.checkpoint.lower() not in ("none", "null", ""):
        epoch, loss = trainer.load_checkpoint(args.checkpoint)
        print(f"체크포인트 로드: epoch={epoch}, loss={loss:.4f}")
        trainer.optimizer = torch.optim.AdamW(
            model.parameters(), lr=args.lr, weight_decay=0.01
        )
        print(f"Optimizer 초기화: lr={args.lr}")
    else:
        print("처음부터 학습 시작 (체크포인트 없음)")

    qa_pairs: list[tuple[str, str]] = []

    if args.data:
        qa_pairs.extend(load_qa_json(args.data))

    if use_korquad:
        korquad_data = load_korquad(max_pairs=args.korquad_max)
        qa_pairs.extend(korquad_data)

    if not qa_pairs:
        print("학습 데이터 없음. --data 또는 --korquad true를 지정하세요.")
        return

    print(f"총 학습 데이터: {len(qa_pairs)}쌍")

    if args.max_answer_len:
        print(f"답변 최대 토큰: {args.max_answer_len}")

    if not args.run_name:
        from datetime import datetime
        data_name = os.path.splitext(os.path.basename(args.data))[0] if args.data else "nodata"
        args.run_name = f"{data_name}_{datetime.now().strftime('%m%d_%H%M')}"

    print(f"Run name: {args.run_name}")

    results = trainer.train(
        qa_pairs, epochs=args.epochs, batch_size=args.batch_size,
        max_len=args.max_len, max_answer_len=args.max_answer_len,
        ckpt_prefix=args.run_name,
    )
    print(f"최종 Loss: {results['train_losses'][-1]:.4f}")

    ckpt_path = os.path.join("checkpoints", f"{args.run_name}_final.pt")
    os.makedirs("checkpoints", exist_ok=True)
    trainer.save_checkpoint(ckpt_path, epoch=args.epochs, loss=results["train_losses"][-1])
    print(f"저장: {ckpt_path}")


if __name__ == "__main__":
    main()
