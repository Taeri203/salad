"""CLI 진입점: python -m salad.rl"""

import argparse
import json
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch

from salad.model import SALADModel
from training.phase3_rl import (
    NightlyTrainer,
    IterationTracker,
    GeminiDataGenerator,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="SALAD v3.0 RL (Gemini)")
    parser.add_argument("--api_key", type=str, required=True)
    parser.add_argument(
        "--mode",
        choices=["now", "nightly", "report", "generate_only", "check_readiness"],
        default="now",
    )
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--checkpoint", "--ckpt", type=str, default=None)
    parser.add_argument("--time", type=str, default="02:00")
    parser.add_argument("--output", type=str, default="data/qa_1000.json",
                        help="generate_only 모드 시 출력 경로")
    args = parser.parse_args()

    # --- report: 모델 로드 불필요 ---
    if args.mode == "report":
        tracker = IterationTracker()
        tracker_path = os.path.join("checkpoints", "tracker.json")
        if os.path.exists(tracker_path):
            tracker.load(tracker_path)
            print(tracker.summary())
        else:
            print("추적 데이터 없음. 먼저 RL 학습을 실행하세요.")
        return

    # --- generate_only: QA 생성만 수행 ---
    if args.mode == "generate_only":
        print(f"[generate_only] {args.samples}개 QA 생성 시작...")
        gen = GeminiDataGenerator(api_key=args.api_key)
        qa_items = gen.generate_batch(n=args.samples)
        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(qa_items, f, ensure_ascii=False, indent=2)
        print(f"[generate_only] {len(qa_items)}개 QA → {args.output} 저장 완료")
        return

    # --- 모델 로드 (check_readiness / now / nightly) ---
    model = SALADModel(hidden=256, heads=8, num_layers=4)
    if args.checkpoint:
        from training.trainer import Trainer

        t = Trainer(model, device=args.device)
        t.load_checkpoint(args.checkpoint)
        print(f"체크포인트 로드: {args.checkpoint}")

    night = NightlyTrainer(model, args.api_key, device=args.device)

    if args.mode == "check_readiness":
        passed, avg = night.check_readiness(n_check=10)
        print(f"결과: {'통과' if passed else '미달'} (평균 {avg:.1f}/100)")
    elif args.mode == "now":
        night.run_one_night(n_samples=args.samples)
    elif args.mode == "nightly":
        night.start_nightly(at_time=args.time)


if __name__ == "__main__":
    main()
