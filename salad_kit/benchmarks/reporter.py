"""Common benchmark result reporter with JSON persistence."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any


@dataclass
class BenchmarkResult:
    model_name: str
    benchmark_type: str
    metrics: dict[str, float] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class BenchmarkReporter:
    """Collect and persist benchmark results."""

    def __init__(self, output_dir: str = "reports") -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.results: list[BenchmarkResult] = []

    def add(self, result: BenchmarkResult) -> None:
        self.results.append(result)

    def save_json(self, filename: str = "benchmark_results.json") -> Path:
        path = self.output_dir / filename
        data = [r.to_dict() for r in self.results]
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        return path

    def summary_table(self) -> str:
        lines = ["| Model | Benchmark | Metric | Value |", "|---|---|---|---|"]
        for r in self.results:
            for k, v in r.metrics.items():
                lines.append(f"| {r.model_name} | {r.benchmark_type} | {k} | {v:.4f} |")
        return "\n".join(lines)
