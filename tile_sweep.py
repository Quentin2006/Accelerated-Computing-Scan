# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy"]
# ///
"""Time inter-block-scan at several tile sizes, to test whether its runtime is
(number of blocks) x (time per hand-off between blocks).

For each COARSE_FACTOR C it builds inter-block-scan/scan-cf<C>.out, whose
tiles are C x 256 elements, and checks it against CUB on every operator at
that tile's edges. Then it times add at a few fixed N, with CUB and
register-tiling timed at the same N in the same run as references.
Everything goes to one CSV, inter-block-scan/tile-sweep.csv, which each run
replaces; the results.csv files bench.py writes are not touched. Run from the
repo root; `uv run graph.py` then draws graphs/tile-sweep.png.

uv run tile_sweep.py                                 # C = 4 8 16 24 32 46
uv run tile_sweep.py --factors 8 16 --sizes 1048575  # fewer builds and sizes

C is at most 46: a tile and its per-thread totals must fit in 48 KB of
static shared memory. A factor that fails its checks is not timed, and the
exit status is 1.
"""

import argparse
import csv
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from bench import CHECK_OPS, OP, REFERENCE, compare, run_scan

KERNEL = "inter-block-scan"
REFERENCES = [REFERENCE, "register-tiling"]  # timed at the same N, same run
BLOCK_DIM = 256  # threads per block in inter-block-scan/main.cu
MAX_FACTOR = 46  # the largest C whose shared buffers fit in 48 KB
DEFAULT_FACTORS = [4, 8, 16, 24, 32, 46]
# One N inside a single tile (latency), and three where the chain of
# hand-offs has from tens to thousands of blocks.
DEFAULT_SIZES = [2047, 65535, 1048575, 16777215]
SWEEP_CSV = Path(KERNEL) / "tile-sweep.csv"
MAX_FAILS_SHOWN = 5


def binary(factor: int) -> str:
    """The build of inter-block-scan with this COARSE_FACTOR."""
    return f"./scan-cf{factor}.out"


def build(factors: list[int]) -> None:
    """Build the references, and one inter-block-scan binary per factor next
    to its scan.out. -B rebuilds every time, so a binary never keeps an old
    factor or old source."""
    for kernel in REFERENCES:
        subprocess.run(["make", "-s", "-B", "-C", kernel], check=True)
    for factor in factors:
        subprocess.run(
            [
                "make",
                "-s",
                "-B",
                "-C",
                KERNEL,
                f"EXTRA=-DCOARSE_FACTOR={factor}",
                f"TARGET={binary(factor)[2:]}",
            ],
            check=True,
        )


def edge_sizes(factor: int) -> list[int]:
    """Sizes a tile of factor x 256 elements can get wrong: one element, one
    short of / exactly / one past a tile, a partial second tile, and enough
    tiles that each one waits on a chain of others."""
    tile = factor * BLOCK_DIM
    return [1, tile - 1, tile, tile + 1, 2 * tile + 1, 64 * tile + 1]


def check(factors: list[int]) -> dict[int, list[str]]:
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
                got = run_scan(KERNEL, op, n, record=False, binary=binary(factor))
                problem = compare(got, wants[op, n])
                if problem is not None:
                    failures[factor].append(f"FAIL C={factor} {op} N={n}: {problem}")
    return failures


def time_sizes(
    factors: list[int], sizes: list[int], tmp: Path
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
        for kernel in REFERENCES:
            if kernel == REFERENCE:
                continue  # timed above; it is what the others are checked against
            path = files.setdefault((kernel, None), tmp / f"{kernel}.csv")
            got = run_scan(kernel, OP, n, record=True, csv_path=str(path))
            problem = compare(got, want)
            if problem is not None:
                failures.append(f"FAIL {kernel} {OP} N={n}: {problem}")
        for factor in factors:
            path = files.setdefault((KERNEL, factor), tmp / f"cf{factor}.csv")
            got = run_scan(
                KERNEL, OP, n, record=True, binary=binary(factor), csv_path=str(path)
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
        "--factors",
        nargs="+",
        type=int,
        default=DEFAULT_FACTORS,
        metavar="C",
        help=f"COARSE_FACTOR values, 1..{MAX_FACTOR} "
        f"(default: {' '.join(map(str, DEFAULT_FACTORS))})",
    )
    p.add_argument(
        "--sizes",
        nargs="+",
        type=int,
        default=DEFAULT_SIZES,
        metavar="N",
        help=f"N to time add at (default: {' '.join(map(str, DEFAULT_SIZES))})",
    )
    args = p.parse_args()
    factors = sorted(set(args.factors))
    sizes = sorted(set(args.sizes))
    if not all(1 <= factor <= MAX_FACTOR for factor in factors):
        p.error(f"--factors must each be 1..{MAX_FACTOR}")
    if not all(n >= 1 for n in sizes):
        p.error("--sizes must each be at least 1")

    build(factors)
    failures = check(factors)
    for factor in factors:
        for failure in failures[factor][:MAX_FAILS_SHOWN]:
            print(failure)
        print(f"{'FAIL' if failures[factor] else 'PASS'} C={factor}")
    passed = [factor for factor in factors if not failures[factor]]

    with tempfile.TemporaryDirectory() as tmp:
        rows, timing_failures = time_sizes(passed, sizes, Path(tmp).resolve())
    for failure in timing_failures:
        print(failure)
    if not rows:
        print(f"no timings recorded; {SWEEP_CSV} left as it was")
        return 1
    with SWEEP_CSV.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {SWEEP_CSV} ({len(rows)} rows)")
    print("next: uv run graph.py  # draws graphs/tile-sweep.png")
    return 1 if len(passed) < len(factors) or timing_failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
