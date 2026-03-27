"""Phase 3 강화학습: Gemini API 기반 자동 학습 파이프라인.

# TODO Phase 3: 실제 Gemini API 연동 후 threshold 자동 최적화
"""

import json
import hashlib
import os
import time
from datetime import datetime
from typing import Optional

import torch
import numpy as np

try:
    import google.generativeai as genai
except ImportError:
    genai = None

try:
    import schedule
except ImportError:
    schedule = None

from salad.model import SALADModel
from .trainer import Trainer


TOPICS = ["코딩", "언어", "논리", "창의", "일상", "전문"]


class GeminiDataGenerator:
    """Gemini API로 학습용 QA 데이터를 생성."""

    def __init__(self, api_key: str, model_name: str = "gemini-3-flash-preview") -> None:
        if genai is None:
            raise ImportError("google-generativeai 패키지를 설치하세요.")
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel(model_name)

    @staticmethod
    def _extract_json(text: str) -> str:
        """Gemini 응답에서 JSON 부분만 추출."""
        text = text.strip()
        if text.startswith("```"):
            lines = text.split("\n")
            start = 1
            end = len(lines) - 1
            for i in range(len(lines) - 1, 0, -1):
                if lines[i].strip().startswith("```"):
                    end = i
                    break
            text = "\n".join(lines[start:end])
        if not text.startswith("[") and "[" in text:
            text = text[text.index("["):]
        if not text.endswith("]") and "]" in text:
            text = text[: text.rindex("]") + 1]
        return text.strip()

    def generate_batch(
        self, n: int = 50, topic: Optional[str] = None
    ) -> list[dict]:
        """QA 쌍 n개 생성.

        Returns:
            [{'question': str, 'ideal_answer': str, 'topic': str, 'depth': int}, ...]
        """
        results: list[dict] = []
        topics = [topic] if topic else TOPICS

        per_topic = max(1, n // len(topics))

        for t in topics:
            prompt = (
                f"주제: {t}\n"
                f"{per_topic}개의 한국어 질문-답변 쌍을 JSON 배열로 생성해주세요.\n"
                f"각 항목: {{\"question\": \"...\", \"ideal_answer\": \"...\", "
                f"\"depth\": 1~10}}\n"
                f"depth는 난이도입니다. 다양한 난이도를 포함해주세요.\n"
                f"반드시 JSON 배열만 출력하세요. 설명 없이 JSON만."
            )
            for attempt in range(3):
                try:
                    response = self.model.generate_content(prompt)
                    text = response.text.strip()
                    text = self._extract_json(text)
                    items = json.loads(text)
                    if not isinstance(items, list):
                        items = [items]
                    for item in items:
                        item["topic"] = t
                        results.append(item)
                    break
                except Exception as e:
                    if attempt == 2:
                        print(f"[GeminiDataGenerator] {t} 생성 실패 (3회 재시도): {e}")
                    else:
                        import time
                        time.sleep(2)

        return results[:n]


class GeminiJudge:
    """Gemini API로 답변 품질을 채점. 빠른 모델(flash) 사용."""

    def __init__(self, api_key: str) -> None:
        if genai is None:
            raise ImportError("google-generativeai 패키지를 설치하세요.")
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel("gemini-3-flash-preview")
        self._cache: dict[str, float] = {}

    def _cache_key(self, question: str, answer: str) -> str:
        raw = f"{question}|||{answer}"
        return hashlib.md5(raw.encode()).hexdigest()

    def score(self, question: str, answer: str, ideal: str) -> float:
        """답변 채점 (0~100), 최대 2회 재시도."""
        key = self._cache_key(question, answer)
        if key in self._cache:
            return self._cache[key]

        prompt = (
            f"질문: {question}\n"
            f"이상적 답변: {ideal}\n"
            f"모델 답변: {answer}\n\n"
            f"모델 답변을 0~100점으로 채점해주세요. 숫자 하나만 출력하세요."
        )
        import re

        for attempt in range(2):
            try:
                response = self.model.generate_content(prompt)
                text = response.text.strip()
                numbers = re.findall(r"\d+\.?\d*", text)
                score = float(numbers[0]) if numbers else 0.0
                score = max(0.0, min(100.0, score))
                self._cache[key] = score
                return score
            except Exception:
                if attempt == 0:
                    time.sleep(1)

        self._cache[key] = 0.0
        return 0.0

    def score_batch(self, items: list[dict]) -> list[float]:
        """배치 채점 (진행률 표시). items: [{'question', 'answer', 'ideal_answer'}, ...]."""
        scores: list[float] = []
        for i, item in enumerate(items):
            if (i + 1) % 20 == 0 or i == 0:
                print(f"    채점 진행: {i + 1}/{len(items)}...")
            s = self.score(item["question"], item["answer"], item["ideal_answer"])
            scores.append(s)
        return scores


class IterationTracker:
    """주제별 최적 반복 횟수 추적기."""

    def __init__(self) -> None:
        self.records: list[dict] = []

    def record(
        self,
        question: str,
        topic: str,
        depth: int,
        n_iter: int,
        score: float,
        delta: float,
    ) -> None:
        self.records.append({
            "question": question,
            "topic": topic,
            "depth": depth,
            "n_iter": n_iter,
            "score": score,
            "delta": delta,
            "timestamp": datetime.now().isoformat(),
        })

    def optimal_iters_by_topic(self) -> dict[str, float]:
        """주제별 최적 반복 횟수 (score 상위 30%의 평균 n_iter)."""
        from collections import defaultdict

        by_topic: dict[str, list[dict]] = defaultdict(list)
        for r in self.records:
            by_topic[r["topic"]].append(r)

        result: dict[str, float] = {}
        for topic, recs in by_topic.items():
            sorted_recs = sorted(recs, key=lambda x: x["score"], reverse=True)
            top_k = max(1, len(sorted_recs) // 3)
            avg_iter = np.mean([r["n_iter"] for r in sorted_recs[:top_k]])
            result[topic] = float(avg_iter)

        return result

    def compute_new_threshold(self) -> float:
        """전체 기록 기반 새 threshold 계산."""
        if not self.records:
            return 0.01
        optimal = self.optimal_iters_by_topic()
        avg_optimal = np.mean(list(optimal.values())) if optimal else 10.0
        return float(max(0.001, min(0.05, 0.1 / avg_optimal)))

    def summary(self) -> dict:
        """현재 추적 통계 요약."""
        if not self.records:
            return {"total_records": 0}
        scores = [r["score"] for r in self.records]
        iters = [r["n_iter"] for r in self.records]
        return {
            "total_records": len(self.records),
            "avg_score": float(np.mean(scores)),
            "avg_iters": float(np.mean(iters)),
            "optimal_by_topic": self.optimal_iters_by_topic(),
            "suggested_threshold": self.compute_new_threshold(),
        }

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.records, f, ensure_ascii=False, indent=2)

    def load(self, path: str) -> None:
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                self.records = json.load(f)


class NightlyTrainer:
    """야간 자동 학습 오케스트레이터."""

    def __init__(
        self,
        model: SALADModel,
        api_key: str,
        save_dir: str = "checkpoints",
        device: str = "cuda",
    ) -> None:
        self.model = model
        self.api_key = api_key
        self.save_dir = save_dir
        self.device = device
        self.generator = GeminiDataGenerator(api_key)
        self.judge = GeminiJudge(api_key)
        self.tracker = IterationTracker()
        self.trainer = Trainer(model, device)

        tracker_path = os.path.join(save_dir, "tracker.json")
        if os.path.exists(tracker_path):
            self.tracker.load(tracker_path)

    def check_readiness(self, n_check: int = 10) -> tuple[bool, float]:
        """Phase 3 진입 기준 확인: 샘플 n_check개 채점 후 평균 10점 이상인지 검사."""
        print("  Phase 3 진입 기준 확인 중...")
        sample_qa = self.generator.generate_batch(n=n_check)
        if not sample_qa:
            print("  QA 생성 실패 — 진입 기준 확인 불가")
            return False, 0.0

        self.model.eval()
        sample_scores: list[float] = []
        for qa in sample_qa:
            answer, _ = self.model.generate(qa["question"], device=self.device)
            score = self.judge.score(qa["question"], answer, qa["ideal_answer"])
            sample_scores.append(score)

        avg_pre = sum(sample_scores) / len(sample_scores)
        print(f"  사전 평균 점수: {avg_pre:.1f}/100")
        passed = avg_pre >= 10.0
        if passed:
            print("  진입 기준 통과 -> RL 시작")
        else:
            print(f"  진입 기준 미달 ({avg_pre:.1f} < 10.0)")
            print("  Phase 2.5 (대규모 사전학습) 를 먼저 진행하세요.")
        return passed, avg_pre

    def run_one_night(self, n_samples: int = 100) -> dict | None:
        """1회 야간 학습 사이클."""
        # Phase 3 진입 기준 체크
        passed, avg_pre = self.check_readiness(n_check=10)
        if not passed:
            return None

        print(f"[{datetime.now()}] Phase 3 RL 학습 시작 (n={n_samples})")

        # Step 1: QA 생성
        print("  [Step 1/6] Gemini QA 생성 중...")
        qa_items = self.generator.generate_batch(n_samples)
        print(f"  생성된 QA: {len(qa_items)}쌍")

        if not qa_items:
            print("  경고: QA 생성 실패. 학습을 건너뜁니다.")
            return {"total_records": 0, "error": "QA 생성 실패"}

        # Step 2: 다양한 순환 횟수로 추론
        print("  [Step 2/6] 다양한 순환 횟수로 추론 중...")
        iter_counts = [1, 5, 20]
        all_results: list[dict] = []

        self.model.eval()
        for idx, item in enumerate(qa_items):
            if (idx + 1) % 10 == 0 or idx == 0:
                print(f"    추론: {idx + 1}/{len(qa_items)}...")
            for n_iter in iter_counts:
                for layer in self.model.layers:
                    layer.max_iter = n_iter
                    layer.gate.threshold = 1e-10

                answer, actual_iters = self.model.generate(
                    item["question"], device=self.device
                )
                all_results.append({
                    "question": item["question"],
                    "answer": answer,
                    "ideal_answer": item["ideal_answer"],
                    "topic": item["topic"],
                    "depth": item.get("depth", 5),
                    "n_iter": n_iter,
                })
        print(f"    추론 완료: {len(all_results)}건")

        # Step 3: 채점
        print(f"  [Step 3/6] Gemini 채점 중 ({len(all_results)}건)...")
        scores = self.judge.score_batch(all_results)
        for r, s in zip(all_results, scores):
            r["score"] = s
            self.tracker.record(
                r["question"], r["topic"], r["depth"], r["n_iter"], s, 0.0
            )
        avg_score = np.mean(scores) if scores else 0
        print(f"    평균 점수: {avg_score:.1f}/100")

        # Step 4: 상위/하위 30% 기반 강화 학습
        print("  [Step 4/6] 강화 학습 (상위 30%)...")
        sorted_results = sorted(all_results, key=lambda x: x["score"], reverse=True)
        top_30 = sorted_results[: max(1, len(sorted_results) // 3)]

        if top_30:
            reinforce_data = [(r["question"], r["ideal_answer"]) for r in top_30]
            self.trainer.train(reinforce_data, epochs=5, batch_size=16)
            print(f"    강화 데이터: {len(reinforce_data)}쌍, 5 epochs 완료")

        # Step 5: threshold 자동 업데이트
        new_threshold = self.tracker.compute_new_threshold()
        for layer in self.model.layers:
            layer.gate.threshold = new_threshold
            layer.max_iter = 20
        print(f"  [Step 5/6] 새 threshold: {new_threshold:.4f}")

        # Step 6: 체크포인트 저장
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        ckpt_path = os.path.join(self.save_dir, f"nightly_{timestamp}.pt")
        self.trainer.save_checkpoint(ckpt_path, epoch=0, loss=0.0)
        self.tracker.save(os.path.join(self.save_dir, "tracker.json"))
        print(f"  [Step 6/6] 저장: {ckpt_path}")

        summary = self.tracker.summary()
        print(f"\n{'='*50}")
        print(f"  Phase 3 RL 결과 요약")
        print(f"{'='*50}")
        print(f"  총 기록:     {summary.get('total_records', 0)}")
        print(f"  평균 점수:   {summary.get('avg_score', 0):.1f}")
        print(f"  평균 반복:   {summary.get('avg_iters', 0):.1f}")
        print(f"  새 threshold: {summary.get('suggested_threshold', 0.01):.4f}")
        optimal = summary.get("optimal_by_topic", {})
        if optimal:
            print(f"  주제별 최적 반복:")
            for topic, iters in optimal.items():
                print(f"    {topic}: {iters:.1f}회")
        print(f"{'='*50}")
        return summary

    def start_nightly(self, at_time: str = "02:00") -> None:
        """매일 지정 시각에 야간 학습 실행."""
        if schedule is None:
            raise ImportError("schedule 패키지를 설치하세요.")

        schedule.every().day.at(at_time).do(self.run_one_night)
        print(f"야간 학습 스케줄 등록: 매일 {at_time}")

        while True:
            schedule.run_pending()
            time.sleep(60)
