# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy"]
# ///
"""Time a coarsened kernel at several tile sizes (COARSE_FACTOR values).

  inter-block-scan (the default): tests whether its runtime is
    (number of blocks) x (time per hand-off between blocks). Times add at a
    few fixed N, with CUB and register-tiling as references.
  register-tiling: tests whether its crossover with scan-scan-add is set by
    how much work the busiest SM gets, in which case the crossover N should
    grow in proportion to the tile size. Times add at the main sweep's sizes
    from 255 up, with CUB and scan-scan-add as references.

For each COARSE_FACTOR C it builds <kernel>/scan-cf<C>.out, whose tiles are
C x 256 elements, and checks it against CUB on every operator at that tile's
edges. Then it times add, with the references timed at the same N in the same
run. Everything goes to one CSV, <kernel>/tile-sweep.csv, which each run
replaces; the results.csv files bench.py writes are not touched. Run from the
repo root; `uv run graph.py` then draws graphs/tile-sweep.png (inter-block-scan)
or graphs/register-tiling-sweep.png (register-tiling).

uv run tile_sweep.py                                 # inter-block-scan, C = 4 8 16 24 32 46
uv run tile_sweep.py --kernel register-tiling        # C = 1 2 4 8 16 32
uv run tile_sweep.py --factors 8 16 --sizes 1048575  # fewer builds and sizes

C is at most 46: a tile and its per-thread totals must fit in 48 KB of
static shared memory. A factor that fails its checks is not timed, and the
exit status is 1.
"""

import argparse
import csv
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from bench import (
    CHECK_OPS,
    DEFAULT_MAX,
    DEFAULT_POINTS,
    OP,
    REFERENCE,
    build_sizes,
    compare,
    run_scan,
)

BLOCK_DIM = 256  # threads per block in both kernels' main.cu
MAX_FACTOR = 46  # the largest C whose shared buffers fit in 48 KB
MAX_FAILS_SHOWN = 5


@dataclass(frozen=True)
class Sweep:
    """What one kernel's sweep times by default."""

    references: list[str]  # timed at the same N, same run; CUB first
    factors: list[int]
    sizes: list[int]


SWEEPS = {
    # One N inside a single tile (latency), and three where the chain of
    # hand-offs has from tens to thousands of blocks.
    "inter-block-scan": Sweep(
        references=[REFERENCE, "register-tiling"],
        factors=[4, 8, 16, 24, 32, 46],
        sizes=[2047, 65535, 1048575, 16777215],
    ),
    # The main sweep's sizes, so C = 8 lines up with results.csv, from 255
    # up: below that every factor is a single tile and only launch latency
    # shows. Powers of two keep the predicted crossovers a factor of 2 apart
    # (note they also give gcd(C, 32)-way bank conflicts in the per-thread
    # loops, which grow with C).
    "register-tiling": Sweep(
        references=[REFERENCE, "scan-scan-add"],
        factors=[1, 2, 4, 8, 16, 32],
        sizes=[n for n in build_sizes(DEFAULT_POINTS, DEFAULT_MAX) if n >= 255],
    ),
}


def binary(factor: int) -> str:
    """The build of the swept kernel with this COARSE_FACTOR."""
    return f"./scan-cf{factor}.out"


def sweep_csv(kernel: str) -> Path:
    return Path(kernel) / "tile-sweep.csv"


def build(kernel: str, references: list[str], factors: list[int]) -> None:
    """Build the references, and one binary of the kernel per factor next to
    its scan.out. -B rebuilds every time, so a binary never keeps an old
    factor or old source."""
    for reference in references:
        subprocess.run(["make", "-s", "-B", "-C", reference], check=True)
    for factor in factors:
        subprocess.run(
            [
                "make",
                "-s",
                "-B",
                "-C",
                kernel,
                f"EXTRA=-DCOARSE_FACTOR={factor}",
                f"TARGET={binary(factor)[2:]}",
            ],
            check=True,
        )


def edge_sizes(factor: int) -> list[int]:
    """Sizes a tile of factor x 256 elements can get wrong: one element, one
    short of / exactly / one past a tile, a partial second tile, enough tiles
    that each one waits on a chain of others, and one past 256 tiles (where
    register-tiling's scanBlockTotals starts a second chunk)."""
    tile = factor * BLOCK_DIM
    return [1, tile - 1, tile, tile + 1, 2 * tile + 1, 64 * tile + 1, 256 * tile + 1]


def check(kernel: str, factors: list[int]) -> dict[int, list[str]]:
    """Every factor's failures against CUB on every operator at its edge
    sizes; an empty list means it passed."""
    wants: dict[tuple[str, int], np.ndarray] = {}  # CUB's answers, shared
    failures: dict[int, list[str]] = {factor: [] for factor in factors}
    for factor in factors:
        print(f"checking C={factor} (tile {factor * BLOCK_DIM})")
        for op in (OP, *CHECK_OPS):
            for n in edge_sizes(factor):
                if (op, n) not in wants:
                    want = run_scan(REFERENCE, op, n, record=False)
                    if want is None:
                        raise SystemExit(f"{REFERENCE} crashed on {op} N={n}")
                    wants[op, n] = want
                got = run_scan(kernel, op, n, record=False, binary=binary(factor))
                problem = compare(got, wants[op, n])
                if problem is not None:
                    failures[factor].append(f"FAIL C={factor} {op} N={n}: {problem}")
    return failures


def time_sizes(
    kernel: str,
    references: list[str],
    factors: list[int],
    sizes: list[int],
    tmp: Path,
) -> tuple[list[dict[str, str]], list[str]]:
    """Time add at every N: the references first, then each factor, each run
    also checked against CUB. Returns the CSV rows, each with its
    coarse_factor and tile (blank for the references), and any failures."""
    files: dict[tuple[str, int | None], Path] = {}
    failures: list[str] = []
    for n in sizes:
        print(f"timing N={n}")
        path = files.setdefault((REFERENCE, None), tmp / f"{REFERENCE}.csv")
        want = run_scan(REFERENCE, OP, n, record=True, csv_path=str(path))
        if want is None:
            raise SystemExit(f"{REFERENCE} crashed on {OP} N={n}")
        for reference in references:
            if reference == REFERENCE:
                continue  # timed above; it is what the others are checked against
            path = files.setdefault((reference, None), tmp / f"{reference}.csv")
            got = run_scan(reference, OP, n, record=True, csv_path=str(path))
            problem = compare(got, want)
            if problem is not None:
                failures.append(f"FAIL {reference} {OP} N={n}: {problem}")
        for factor in factors:
            path = files.setdefault((kernel, factor), tmp / f"cf{factor}.csv")
            got = run_scan(
                kernel, OP, n, record=True, binary=binary(factor), csv_path=str(path)
            )
            problem = compare(got, want)
            if problem is not None:
                failures.append(f"FAIL C={factor} {OP} N={n}: {problem}")

    rows: list[dict[str, str]] = []
    for (_, factor), path in files.items():
        if not path.exists():  # every run of it crashed
            continue
        with path.open(newline="") as f:
            for record in csv.DictReader(f):
                rows.append(
                    {
                        "coarse_factor": "" if factor is None else str(factor),
                        "tile": "" if factor is None else str(factor * BLOCK_DIM),
                        **record,
                    }
                )
    return rows, failures


def main() -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--kernel",
        choices=list(SWEEPS),
        default="inter-block-scan",
        help="the kernel to sweep (default: inter-block-scan)",
    )
    p.add_argument(
        "--factors",
        nargs="+",
        type=int,
        metavar="C",
        help=f"COARSE_FACTOR values, 1..{MAX_FACTOR} (default: per kernel, "
        + "; ".join(
            f"{k}: {' '.join(map(str, s.factors))}" for k, s in SWEEPS.items()
        )
        + ")",
    )
    p.add_argument(
        "--sizes",
        nargs="+",
        type=int,
        metavar="N",
        help="N to time add at (default: per kernel; "
        f"inter-block-scan: {' '.join(map(str, SWEEPS['inter-block-scan'].sizes))}; "
        "register-tiling: the main sweep's sizes from 255 up)",
    )
    args = p.parse_args()
    kernel: str = args.kernel
    sweep = SWEEPS[kernel]
    factors = sorted(set(args.factors or sweep.factors))
    sizes = sorted(set(args.sizes or sweep.sizes))
    if not all(1 <= factor <= MAX_FACTOR for factor in factors):
        p.error(f"--factors must each be 1..{MAX_FACTOR}")
    if not all(n >= 1 for n in sizes):
        p.error("--sizes must each be at least 1")
    out = sweep_csv(kernel)

    build(kernel, sweep.references, factors)
    failures = check(kernel, factors)
    for factor in factors:
        for failure in failures[factor][:MAX_FAILS_SHOWN]:
            print(failure)
        print(f"{'FAIL' if failures[factor] else 'PASS'} C={factor}")
    passed = [factor for factor in factors if not failures[factor]]

    with tempfile.TemporaryDirectory() as tmp:
        rows, timing_failures = time_sizes(
            kernel, sweep.references, passed, sizes, Path(tmp).resolve()
        )
    for failure in timing_failures:
        print(failure)
    if not rows:
        print(f"no timings recorded; {out} left as it was")
        return 1
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {out} ({len(rows)} rows)")
    print("next: uv run graph.py")
    return 1 if len(passed) < len(factors) or timing_failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
