"""Local CI script: lint + compile + unit tests.

Usage:
    python scripts/ci.py            # unit tests only
    python scripts/ci.py --full     # include integration tests
"""

from __future__ import annotations

import argparse
import subprocess
import sys


def run(cmd: list[str], label: str) -> bool:
    print(f"\n{'='*60}")
    print(f"  {label}")
    print(f"{'='*60}\n")
    result = subprocess.run(cmd, cwd=".")
    ok = result.returncode == 0
    status = "PASS" if ok else "FAIL"
    print(f"\n  [{status}] {label}\n")
    return ok


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true", help="Include integration tests")
    args = parser.parse_args()

    steps: list[tuple[list[str], str]] = [
        ([sys.executable, "-m", "ruff", "check", "salad_kit/", "tests/"], "Ruff lint"),
        ([sys.executable, "-m", "compileall", "salad_kit"], "Compile check"),
        (
            [
                sys.executable, "-m", "pytest", "tests/",
                "-m", "not integration", "-v", "--timeout=30",
                "--cov=salad_kit", "--cov-report=term-missing",
            ],
            "Unit tests + coverage",
        ),
    ]

    if args.full:
        steps.append(
            ([sys.executable, "-m", "pytest", "tests/integration/", "-m", "integration", "-v", "--timeout=300"], "Integration tests"),
        )

    results = []
    for cmd, label in steps:
        results.append((label, run(cmd, label)))

    print(f"\n{'='*60}")
    print("  SUMMARY")
    print(f"{'='*60}")
    all_ok = True
    for label, ok in results:
        mark = "OK" if ok else "FAIL"
        print(f"  [{mark}] {label}")
        if not ok:
            all_ok = False

    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
