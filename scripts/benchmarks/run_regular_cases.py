"""Run the 0.925 baseline case set against the already started test service.

No A/B: this runs a single fixed profile against an already started service.
The launch parameters mirror
``config/benchmarks/profile_matrix.json`` (``fixed_launch`` + ``baseline_chunk``)
plus the ``1m`` launch args from ``config/benchmarks/regular.json``. Only the
image differs from the original matrix run, so the receipt binds the image and
the scheduling parameters read back from the live container.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

from scripts import bench_common as bench
from scripts.benchmarks.baseline_compare import BASE_URL
from scripts.benchmarks.full_metric_suite import REGULAR_CASES

# Per-case wall-clock budget: the long-context matrices need the most room.
CASE_TIMEOUTS = {
    "matrix_single": 7200,
    "matrix_concurrent": 10800,
    "short_concurrency": 3600,
    "single_prefill": 3600,
    "single_decode": 1800,
}
LAUNCH_OPTIONS = (
    "--max-model-len",
    "--gpu-memory-utilization",
    "--max-num-batched-tokens",
    "--max-num-seqs",
    "--speculative-config",
)


def read_launch(name: str) -> dict[str, object]:
    """Read the image and scheduling options back from the running container."""
    image = bench.inspect_container(name).image
    argv = bench.container_command(name)
    options: dict[str, object] = {}
    for flag in LAUNCH_OPTIONS:
        if flag not in argv:
            continue
        value = argv[argv.index(flag) + 1]
        if flag == "--speculative-config":
            spec = json.loads(value)
            options["draft_sample_method"] = spec.get("draft_sample_method")
            options["num_speculative_tokens"] = spec.get("num_speculative_tokens")
        else:
            options[flag.removeprefix("--")] = value
    return {"image": image, **options}


def run_case(case: str, timeout: float, result_dir: Path) -> int:
    return subprocess.run(
        [
            "python3.10", "-m", "scripts.benchmarks.bench_regular",
            "--base-url", BASE_URL,
            "--case", case,
            "--output", str(result_dir / f"{case}.json"),
            "--timeout", str(timeout),
        ],
        check=False,
    ).returncode


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True, help="test container name")
    parser.add_argument("--result-dir", type=Path, required=True)
    parser.add_argument("--health-timeout", type=float, default=1800)
    args = parser.parse_args()

    args.result_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, object] = {
        "status": "FAIL",
        "profile": "0.925-matrix",
        "launch": read_launch(args.name),
        "cache_policy": "cold: per-request cache_salt, cached_tokens must be 0",
        "seed_source": "config/benchmarks/regular.json cell_seed()",
        "cases": {},
        "started_at": time.time(),
    }
    try:
        bench.wait_health(BASE_URL, args.health_timeout)
        for case in REGULAR_CASES:
            report["cases"][case] = run_case(
                case, CASE_TIMEOUTS[case], args.result_dir
            )
        report["status"] = (
            "PASS" if all(code == 0 for code in report["cases"].values()) else "FAIL"
        )
    finally:
        subprocess.run(["docker", "stop", "--time", "120", args.name], check=False)
        logs = subprocess.run(
            ["docker", "logs", args.name], capture_output=True, text=True, check=False
        )
        (args.result_dir / "server.log").write_text(logs.stdout + logs.stderr)
        report["finished_at"] = time.time()
        (args.result_dir / "summary.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n"
        )
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
