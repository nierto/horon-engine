#!/usr/bin/env python3
"""Criterion benchmark regression checker for horon-engine CI (G6).

Reads Criterion's `estimates.json` files under `target/criterion` and compares
two baselines (default: `base` vs `new`), or reads Criterion's precomputed
`change/estimates.json`. Fails with exit code 1 if any benchmark regresses
beyond `--threshold` (default 0.15 = +15%).

Usage:
    python3 scripts/check_bench_regression.py --base base --head new --threshold 0.15
    python3 scripts/check_bench_regression.py --criterion-dir target/criterion --base g070 --head new
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple


def load_median(path: Path) -> Tuple[float, float, float]:
    """Return (point_estimate_ns, ci_low_ns, ci_high_ns) from estimates.json."""
    data = json.loads(path.read_text(encoding="utf-8"))
    med = data["median"]
    ci = med["confidence_interval"]
    return (
        float(med["point_estimate"]),
        float(ci["lower_bound"]),
        float(ci["upper_bound"]),
    )


def format_ns(ns: float) -> str:
    if ns >= 1e9:
        return f"{ns / 1e9:.3f} s"
    if ns >= 1e6:
        return f"{ns / 1e6:.3f} ms"
    if ns >= 1e3:
        return f"{ns / 1e3:.2f} us"
    return f"{ns:.1f} ns"


def discover_benchmarks(
    criterion_dir: Path, base_name: str, head_name: str
) -> List[Tuple[str, Path, Path, Optional[Path]]]:
    """Discover all benchmarks that have both `base_name` and `head_name` estimates."""
    found: List[Tuple[str, Path, Path, Optional[Path]]] = []
    for head_file in sorted(criterion_dir.rglob(f"{head_name}/estimates.json")):
        bench_dir = head_file.parent.parent
        base_file = bench_dir / base_name / "estimates.json"
        if not base_file.is_file():
            continue
        rel = bench_dir.relative_to(criterion_dir).as_posix()
        change_file = bench_dir / "change" / "estimates.json"
        found.append(
            (rel, base_file, head_file, change_file if change_file.is_file() else None)
        )
    return found


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Check Criterion benchmarks for performance regressions."
    )
    parser.add_argument(
        "--criterion-dir",
        type=Path,
        default=Path("target/criterion"),
        help="Path to Criterion output directory (default: target/criterion)",
    )
    parser.add_argument(
        "--base",
        default="base",
        help="Baseline directory name under each benchmark (default: base)",
    )
    parser.add_argument(
        "--head",
        default="new",
        help="Head/candidate directory name under each benchmark (default: new)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.15,
        help="Max allowed regression fraction, e.g. 0.15 = +15%% slower (default: 0.15)",
    )
    parser.add_argument(
        "--use-ci-lower-bound",
        action="store_true",
        help="Require statistical significance: head CI lower > base CI upper * (1 + threshold)",
    )
    parser.add_argument(
        "--summary",
        action="store_true",
        help="Append Markdown report to $GITHUB_STEP_SUMMARY if set",
    )
    args = parser.parse_args()

    if not args.criterion_dir.is_dir():
        print(f"ERROR: criterion directory not found: {args.criterion_dir}", file=sys.stderr)
        return 2

    benches = discover_benchmarks(args.criterion_dir, args.base, args.head)
    if not benches:
        print(
            f"ERROR: no comparable benchmarks found with base='{args.base}' and head='{args.head}' "
            f"under {args.criterion_dir}",
            file=sys.stderr,
        )
        return 2

    rows: List[Tuple[float, str, float, float, bool]] = []
    regressions: List[Tuple[str, float, float, float]] = []

    for name, base_path, head_path, _change_path in benches:
        base_med, _base_lo, base_hi = load_median(base_path)
        head_med, head_lo, _head_hi = load_median(head_path)
        if base_med <= 0.0:
            continue
        rel_change = (head_med - base_med) / base_med
        if args.use_ci_lower_bound:
            regressed = rel_change > args.threshold and head_lo > base_hi * (1.0 + args.threshold)
        else:
            regressed = rel_change > args.threshold
        rows.append((rel_change, name, base_med, head_med, regressed))
        if regressed:
            regressions.append((name, base_med, head_med, rel_change))

    rows.sort(key=lambda r: r[0], reverse=True)

    lines = [
        f"## horon-engine Benchmark Comparison (`{args.base}` -> `{args.head}`)",
        "",
        f"Threshold: **+{args.threshold * 100:.1f}%** | Benchmarks compared: **{len(rows)}** | Regressions: **{len(regressions)}**",
        "",
        "| Benchmark | Base (median) | Head (median) | Delta | Status |",
        "|---|---:|---:|---:|---|",
    ]
    for rel, name, base_med, head_med, regressed in rows:
        sign = "+" if rel >= 0 else ""
        if regressed:
            status = "REGRESSION"
        elif rel <= -0.05:
            status = "faster"
        else:
            status = "ok"
        lines.append(
            f"| `{name}` | {format_ns(base_med)} | {format_ns(head_med)} | {sign}{rel * 100:.1f}% | {status} |"
        )

    report = "\n".join(lines) + "\n"
    print(report)

    if args.summary and os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as fh:
            fh.write(report)

    if regressions:
        print(
            f"FAIL: {len(regressions)} benchmark(s) regressed by more than +{args.threshold * 100:.1f}%:",
            file=sys.stderr,
        )
        for name, base_med, head_med, rel in regressions:
            print(
                f"  - {name}: {format_ns(base_med)} -> {format_ns(head_med)} (+{rel * 100:.1f}%)",
                file=sys.stderr,
            )
        return 1

    print(f"PASS: 0 regressions exceeding +{args.threshold * 100:.1f}% across {len(rows)} benchmarks.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
