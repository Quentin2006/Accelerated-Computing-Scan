# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "matplotlib"]
# ///
"""Graph every <kernel>/results.csv that exists: five figures in graphs/ that
compare all kernels on add, and a runtime, bandwidth, and roofline next to each
implementation. If tile_sweep.py has written inter-block-scan/tile-sweep.csv,
also graphs/tile-sweep.png: inter-block-scan's time against its tile size. If
`tile_sweep.py --kernel register-tiling` has written
register-tiling/tile-sweep.csv, also graphs/register-tiling-sweep.png:
register-tiling's time over scan-scan-add's, one line per tile size.

uv run graph.py   # write every figure for the CSVs that exist; exit 1 if
                  # there is nothing to graph

Reading the CSVs needs no GPU and no nvcc, so this runs wherever they are
committed. Run it after `uv run bench.py` (and `uv run tile_sweep.py`) has
recorded the timings.
"""

import csv
from collections.abc import Callable
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Literal

import matplotlib

matplotlib.use("Agg")  # no display needed: write the figures to files

import matplotlib.pyplot as plt  # after matplotlib.use: only the Agg backend
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import LogNorm
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter, NullLocator
from matplotlib.typing import LineStyleType

REFERENCE = "cub"  # library scan the others are checked against
# Slide approaches: all 7 in graphs/runtime.png, and the 6 GPU ones in graphs/roofline.png.
KERNELS = [
    "naive",
    "kogge-stone-double-buffering",
    "scan-scan-add",
    "register-tiling",
    "inter-block-scan",
]
ALL_KERNELS = [REFERENCE, *KERNELS]
RUNTIME_KERNELS = ["seq", *ALL_KERNELS]
# Implementations that still get per-kernel figures (<kernel>/runtime.png,
# bandwidth.png, roofline.png) without being plotted in graphs/.
SOLO_KERNELS = ["kogge-stone"]
CSV_NAME = "results.csv"
GRAPH_DIR = "graphs"
OP = "add"  # the only operator that is timed and graphed
CMAP = "viridis_r"  # colour by N: light for small N, dark for large
NEUTRAL = "0.35"  # roofline legend markers: colour there means N, so shape only
# One colour per kernel, the same in every figure (matplotlib's tab10 cycle)
COLORS = {kernel: f"C{i}" for i, kernel in enumerate([*RUNTIME_KERNELS, *SOLO_KERNELS])}
# One marker shape per kernel, the same in every figure: the roofline uses
# colour for N, so shape is what distinguishes the kernels there.
MARKERS = {
    "cub": "o",
    "kogge-stone": "s",
    "kogge-stone-double-buffering": "^",
    "scan-scan-add": "D",
    "register-tiling": "X",
    "inter-block-scan": "P",
    "seq": "v",
    "naive": "*",
}
# How many distinct N the roofline plots: the smallest, the largest and evenly
# spaced (in log N) sizes between. All of them would pile up in two columns.
ROOFLINE_SIZES = 12
# The two intensities the kernels are built to: useful work (N-1 ops, so about
# 1 per element) over the DRAM bytes each design moves. Small N sit left of
# their line, where N-1 and per-block overheads still count. Each label's side
# of its line keeps the two labels apart.
INTENSITIES = [
    (1 / 16, "16N bytes: three launches", "left"),
    (1 / 8, "8N bytes: one pass", "right"),
]
# The tile sweep (tile_sweep.py): inter-block-scan built at several tile
# sizes, with CUB and register-tiling timed at the same N as references.
SWEEP_KERNEL = "inter-block-scan"
SWEEP_CSV = Path(SWEEP_KERNEL) / "tile-sweep.csv"
SWEEP_REFERENCES: dict[str, LineStyleType] = {REFERENCE: "--", "register-tiling": ":"}
# The hand-off model, time = blocks x time per hand-off, is fitted to and
# drawn over only the runs with at least this many blocks. With fewer, launch
# latency and one block's own scan are most of the time.
CHAIN_BLOCKS = 64
# The coarsening sweep (tile_sweep.py --kernel register-tiling):
# register-tiling at several tile sizes, drawn as its time over
# scan-scan-add's at the same N, to see whether the crossover tracks the tile.
RT_SWEEP_KERNEL = "register-tiling"
RT_SWEEP_CSV = Path(RT_SWEEP_KERNEL) / "tile-sweep.csv"
RT_BASELINE = "scan-scan-add"
# The RTX A2000's SMs. The CSVs name the device but don't record its SM count,
# which the "one tile per SM" markers need.
SM_COUNT = 26


@dataclass(frozen=True)
class Row:
    """The columns of one results.csv row that the graphs use."""

    op: str
    device: str
    n: float
    median_ms: float
    min_ms: float
    stddev_ms: float
    flops: float
    gbs: float
    gflops: float
    pct_peak_bw: float
    peak_gbs: float
    peak_gflops: float
    est_bytes: float


def parse_row(record: dict[str, str]) -> Row:
    """The Row in one CSV record (as csv.DictReader gives it)."""
    values: dict[str, Any] = {
        field.name: record[field.name]
        if field.type is str
        else float(record[field.name])
        for field in fields(Row)
    }
    return Row(**values)


def load_results(kernel: str) -> list[Row] | None:
    """Every row of <kernel>/results.csv, or None if it is missing or empty."""
    path = Path(kernel) / CSV_NAME
    if not path.exists():
        return None
    with path.open(newline="") as f:
        # device names hold commas, so let the csv module handle the quoting
        rows = [parse_row(record) for record in csv.DictReader(f)]
    return rows or None


@dataclass(frozen=True)
class SweepRow:
    """One add timing from tile_sweep.py. factor and tile are the
    COARSE_FACTOR and elements per block it was built with, or None for a
    reference kernel timed at the same N."""

    kernel: str
    factor: int | None
    tile: int | None
    row: Row


def load_sweep(path: Path) -> list[SweepRow] | None:
    """Every add row of a tile sweep's CSV, or None if it is missing or has
    none."""
    if not path.exists():
        return None
    with path.open(newline="") as f:
        sweep = [
            SweepRow(
                kernel=record["kernel"],
                factor=int(record["coarse_factor"]) if record["coarse_factor"] else None,
                tile=int(record["tile"]) if record["tile"] else None,
                row=parse_row(record),
            )
            for record in csv.DictReader(f)
            if record["op"] == OP
        ]
    return sweep or None


def no_data(ax: Axes, what: str) -> None:
    """Say so in the middle of an empty panel."""
    ax.text(0.5, 0.5, f"no {what} data", transform=ax.transAxes, ha="center", va="center")


def machine_peaks(points: list[Row]) -> tuple[float, float] | None:
    """The GPU's peak GB/s and peak GFLOP/s from the CSV, or None without them."""
    peak_gbs = max(r.peak_gbs for r in points)
    peak_gflops = max(r.peak_gflops for r in points)
    return (peak_gbs, peak_gflops) if peak_gbs > 0 and peak_gflops > 0 else None


def roof(peak_gbs: float, peak_gflops: float, ai: np.ndarray) -> np.ndarray:
    """The machine's ceiling at each arithmetic intensity: min(peak GFLOP/s, peak GB/s x AI)."""
    return np.minimum(peak_gflops, peak_gbs * ai)


def draw_ceiling(ax: Axes, points: list[Row], xlim: tuple[float, float]) -> list[Line2D]:
    """The machine's ceiling across xlim, with an x at its ridge point when
    the ridge is inside xlim. Returns the extra legend handles: the ceiling
    and the ridge."""
    peaks = machine_peaks(points)
    if peaks is None:
        return []  # no driver peaks in the CSV: points only
    peak_gbs, peak_gflops = peaks

    ridge_ai = peak_gflops / peak_gbs  # FLOP/B where the ceiling changes slope
    ai = np.geomspace(xlim[0], xlim[1], 400)
    ax.plot(
        ai,
        roof(peak_gbs, peak_gflops, ai),
        linestyle="--",
        linewidth=1.5,
        color=NEUTRAL,
    )
    if xlim[0] <= ridge_ai <= xlim[1]:
        ax.plot(ridge_ai, peak_gflops, marker="x", markersize=8, color="black")
    return [
        Line2D(
            [],
            [],
            linestyle="--",
            linewidth=1.5,
            color=NEUTRAL,
            label=f"ceiling: {peak_gbs:.0f} GB/s, {peak_gflops:.0f} GFLOP/s",
        ),
        Line2D(
            [],
            [],
            linestyle="none",
            marker="x",
            markersize=8,
            color="black",
            label=f"ridge: AI {ridge_ai:.1f} FLOP/B",
        ),
    ]


def roofline_sizes(series: dict[str, list[Row]]) -> set[float]:
    """A few distinct N for the roofline, from the sizes that were run: the
    smallest and largest N > 1 and evenly spaced (in log N) sizes between,
    ROOFLINE_SIZES in all. Each target takes the nearest N that was run, so
    with a sweep coarser than the targets some collide and fewer are left."""
    ns = sorted({r.n for rows in series.values() for r in rows if r.n > 1})
    if not ns:
        return set()
    logs = np.log(ns)
    targets = np.geomspace(ns[0], ns[-1], ROOFLINE_SIZES)
    return {ns[int(np.argmin(np.abs(logs - np.log(t))))] for t in targets}


def draw_intensities(ax: Axes) -> None:
    """A dotted vertical line at each design's intensity, labelled up the
    line: the 16N label on its left, the 8N label on its right, so the two
    never overlap."""
    for ai, label, side in INTENSITIES:
        ax.axvline(ai, color=NEUTRAL, linestyle=":", linewidth=1.2, zorder=1)
        ax.annotate(
            f"{label}, AI {ai:g}",
            xy=(ai, 0.98),
            xycoords=ax.get_xaxis_transform(),  # x in data, y in axes fraction
            xytext=(-6 if side == "left" else 6, 0),  # clear of the markers
            textcoords="offset points",
            rotation=90,
            ha="right" if side == "left" else "left",
            va="top",
            fontsize=8,
            color=NEUTRAL,
            # the roof crosses both labels; it passes behind them
            bbox={"boxstyle": "square,pad=0.1", "facecolor": "white", "edgecolor": "none"},
        )


def draw_roofline(
    ax: Axes,
    series: dict[str, list[Row]],
    extent: tuple[float, float] | None,
    sizes: set[float],
) -> list[Line2D]:
    """The add rows at `sizes` (roofline_sizes): x is the minimum ops per
    estimated byte moved, colour means N, marker shape means kernel. Dotted
    lines mark the two intensities the kernels are built to.

    Returns the extra legend handles (ceiling, ridge)."""
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("arithmetic intensity (FLOP/B, estimated traffic)")
    ax.set_ylabel("useful GFLOP/s")

    points: list[Row] = []
    if extent is not None:
        norm = LogNorm(vmin=extent[0], vmax=extent[1])
        for kernel, rows in series.items():
            at = [
                r
                for r in rows
                if r.n in sizes
                and r.est_bytes > 0
                and r.flops > 0
                and r.gflops > 0
            ]
            if not at:
                continue
            ax.scatter(
                [r.flops / r.est_bytes for r in at],
                [r.gflops for r in at],
                c=[r.n for r in at],
                norm=norm,
                cmap=CMAP,
                marker=MARKERS[kernel],
                s=30,
                linewidths=0.5,
                edgecolors="0.2",
                zorder=3,
            )
            points.extend(at)
    if not points:
        no_data(ax, OP)
        return []

    # A fixed window from left of the smallest N's points (whose intensity
    # drifts down to ~0.03, see INTENSITIES) to just past the ridge, so the
    # whole roof, both slopes, is in view. Labelled ticks at 1, 2 and 5 per
    # decade; unlabelled tick marks at the rest.
    xlim = (0.02, 32)
    ax.set_xlim(*xlim)
    ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5), numticks=20))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _pos: f"{value:g}"))
    ax.xaxis.set_minor_locator(
        LogLocator(base=10, subs=(3, 4, 6, 7, 8, 9), numticks=20)
    )
    ax.xaxis.set_minor_formatter(NullFormatter())
    draw_intensities(ax)

    # The y axis covers the points and the ceiling over the visible x range,
    # up to the compute peak at the right edge. Plain numbers on the majors,
    # nothing on the minors.
    ys = [r.gflops for r in points]
    peaks = machine_peaks(points)
    if peaks is not None:
        ys += [float(v) for v in roof(*peaks, np.array(xlim)) if v > 0]
    ax.set_ylim(min(ys) / 2, max(ys) * 2)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _pos: f"{value:g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    return draw_ceiling(ax, points, xlim)


def draw_vs_n(
    ax: Axes,
    series: dict[str, list[Row]],
    *,
    y: Callable[[Row], float],
    ylabel: str,
    yerr: Callable[[Row], tuple[float, float]] | None = None,
    log_y: bool = True,
    ylim: tuple[float, float] | None = None,
    reference: float | None = None,
) -> None:
    """One quantity against N > 1, one line per kernel, marker shape and colour
    per kernel.

    `y` picks the plotted value. `yerr` adds asymmetric error bars around it
    (down to the value it returns first, up by the second); without it there
    are no bars. `reference` draws a dashed horizontal line (CUB's ratio of 1
    on vs-cub). A linear y axis with a fixed `ylim` is how the bandwidth
    figures hold their 0-100 % scale."""
    ax.set_xscale("log")
    if log_y:
        ax.set_yscale("log")
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.set_xlabel("N (elements)")
    ax.set_ylabel(ylabel)
    if reference is not None:
        ax.axhline(reference, color=NEUTRAL, linestyle="--", linewidth=1.5)

    drawn = False
    for kernel, rows in series.items():
        points = [r for r in rows if r.n > 1 and y(r) > 0]
        if not points:
            continue
        points.sort(key=lambda r: r.n)
        ys = [y(r) for r in points]
        bars: np.ndarray | None = None
        if yerr is not None:
            errs = [yerr(r) for r in points]  # one per point, computed once
            bars = np.array([[down for down, _ in errs], [up for _, up in errs]])
        ax.errorbar(
            [r.n for r in points],
            ys,
            yerr=bars,
            fmt=f"{MARKERS[kernel]}-",
            markersize=4,
            linewidth=1.2,
            capsize=2,
            color=COLORS[kernel],
        )
        drawn = True

    if not drawn:
        no_data(ax, OP)


def runtime_limits(series: dict[str, list[Row]]) -> tuple[float, float] | None:
    """One log y-range for every per-kernel runtime figure: all kernels."""
    values: list[float] = []
    for rows in series.values():
        for r in rows:
            if r.n > 1 and r.median_ms > 0 and r.min_ms > 0:
                values += [r.min_ms, r.median_ms, r.median_ms + r.stddev_ms]
    if not values:
        return None
    lo, hi = min(values), max(values)
    return (lo / 2, hi * 2)  # headroom, so error bars stay off the edges


def n_extent(series: dict[str, list[Row]]) -> tuple[float, float] | None:
    """The smallest and largest N > 1 in series, or None if there is none."""
    ns = [r.n for rows in series.values() for r in rows if r.n > 1]
    if not ns:
        return None
    lo, hi = min(ns), max(ns)
    return (lo, hi) if lo < hi else (lo / 2, hi * 2)


def add_size_legend(
    fig: Figure, sizes: set[float], extent: tuple[float, float]
) -> None:
    """One legend entry per N the roofline plots, smallest first, in the
    colour its points have (the same log scale over extent), so each size
    reads off exactly instead of from a gradient."""
    norm = LogNorm(vmin=extent[0], vmax=extent[1])
    cmap = matplotlib.colormaps[CMAP]
    handles = [
        Line2D(
            [],
            [],
            linestyle="none",
            marker="o",
            markersize=7,
            markerfacecolor=cmap(norm(n)),
            markeredgecolor="0.2",  # so the palest yellow still shows
            markeredgewidth=0.5,
            label=f"{int(n):,}",
        )
        for n in sorted(sizes)
    ]
    fig.legend(
        handles=handles,
        loc="outside right lower",
        fontsize=8,
        title="N (elements)",
        title_fontsize=9,
    )


def add_runtime_note(fig: Figure) -> None:
    """Say what the error bars are, under the panel of a runtime figure."""
    fig.supxlabel("error bars: fastest run to +1σ", fontsize=8, color=NEUTRAL)


def add_legend(
    fig: Figure,
    series: dict[str, list[Row]],
    extra: list[Line2D],
    *,
    neutral: bool = False,
    loc: Literal["outside right center", "outside right upper"] = "outside right center",
) -> None:
    """One legend beside the panel: inside an axes it would cover the data.

    `neutral` greys the kernel markers, for the roofline where colour means N.
    `loc` moves it, for the roofline, which stacks a second legend under it."""
    handles = [
        Line2D(
            [],
            [],
            linestyle="none",
            marker=MARKERS[kernel],
            markersize=7,
            color=NEUTRAL if neutral else COLORS[kernel],
            label=kernel,
        )
        for kernel in series
    ]
    if not handles and not extra:
        return
    fig.legend(
        handles=handles + extra,
        # centre height by default, not top: a legend at the top can run
        # into the figure title
        loc=loc,
        fontsize=9,
        title=None
        if not handles
        else ("kernel" if len(series) == 1 else "kernels"),
    )


def device_names(series: dict[str, list[Row]]) -> str:
    """The GPU(s) the CSV rows were measured on."""
    names = sorted({r.device for rows in series.values() for r in rows})
    return ", ".join(names) if names else "unknown device"


def save(fig: Figure, path: Path) -> None:
    """Write one figure and close it."""
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"wrote {path}")


def single_panel(figsize: tuple[float, float] = (8.5, 5.5)) -> tuple[Figure, Axes]:
    """One empty, gridded panel with the constrained layout every figure uses."""
    fig, ax = plt.subplots(figsize=figsize, layout="constrained")
    ax.grid(True, which="both", alpha=0.3)
    return fig, ax


def runtime_error(r: Row) -> tuple[float, float]:
    """The asymmetric bar around a median: down to the fastest run, up by 1σ."""
    return (max(r.median_ms - r.min_ms, 0.0), r.stddev_ms)


def runtime_figure(
    series: dict[str, list[Row]], title: str, ylim: tuple[float, float] | None = None
) -> Figure:
    """A median-time panel; `title` prefixes the figure title, e.g. "add" or
    "register-tiling, add". `ylim` shares one time scale across kernels."""
    fig, ax = single_panel()
    fig.suptitle(f"{title}: median time on {device_names(series)}")
    draw_vs_n(
        ax,
        series,
        y=lambda r: r.median_ms,
        ylabel="median time (ms)",
        yerr=runtime_error,
    )
    if ylim is not None:
        ax.set_ylim(*ylim)
    add_runtime_note(fig)
    return fig


def bandwidth_figure(series: dict[str, list[Row]], title: str) -> Figure:
    """A useful-bandwidth panel on a fixed 0-100 % axis; `title` as above."""
    fig, ax = single_panel()
    fig.suptitle(f"{title}: useful bandwidth on {device_names(series)}")
    draw_vs_n(
        ax,
        series,
        y=lambda r: r.pct_peak_bw,
        ylabel="useful bandwidth (% of peak DRAM)",
        log_y=False,
        ylim=(0, 100),
    )
    return fig


def bandwidth_gbs_figure(series: dict[str, list[Row]], title: str) -> Figure:
    """A useful-bandwidth panel in GB/s (for devices without peak specs, e.g. CPU)."""
    fig, ax = single_panel()
    fig.suptitle(f"{title}: useful bandwidth on {device_names(series)}")
    draw_vs_n(
        ax,
        series,
        y=lambda r: r.gbs,
        ylabel="useful bandwidth (GB/s)",
        log_y=False,
    )
    return fig


def roofline_figure(
    series: dict[str, list[Row]], title: str, extent: tuple[float, float] | None
) -> Figure:
    """A roofline panel with the shared N colour scale; `title` prefixes the
    figure title, e.g. "add" or "register-tiling, add"."""
    fig, ax = single_panel()
    # over the axes, not the figure: the legends sit at the top right, and a
    # long title centred over the whole figure runs under them
    ax.set_title(f"{title}: roofline on {device_names(series)}", fontsize="large")
    sizes = roofline_sizes(series)
    extras = draw_roofline(ax, series, extent, sizes)
    # two legends down the right: the kernels (shape) and ceiling at the
    # top, the N each colour stands for below them
    add_legend(fig, series, extras, neutral=True, loc="outside right upper")
    if extent is not None:
        add_size_legend(fig, sizes, extent)
    return fig


def write_shared_figures(
    gpu_series: dict[str, list[Row]],
    runtime_series: dict[str, list[Row]],
    extent: tuple[float, float] | None,
) -> None:
    """graphs/: the five figures that put the slide kernels on one panel."""
    out = Path(GRAPH_DIR)
    out.mkdir(parents=True, exist_ok=True)

    fig = runtime_figure(runtime_series, "add")
    add_legend(fig, runtime_series, [])
    save(fig, out / "runtime.png")

    fig = bandwidth_figure(gpu_series, "add")
    add_legend(fig, gpu_series, [])
    save(fig, out / "bandwidth.png")

    fig, ax = single_panel()
    fig.suptitle(f"add: time per element on {device_names(runtime_series)}")
    draw_vs_n(
        ax,
        runtime_series,
        y=lambda r: r.median_ms * 1e6 / r.n,
        ylabel="time per element (ns)",
    )
    add_legend(fig, runtime_series, [])
    save(fig, out / "per-element.png")

    # CUB itself is only the dashed ratio-1 line, not a plotted series, so it
    # leaves the legend's markers to the kernels that are plotted.
    cub = {
        r.n: r.median_ms
        for r in gpu_series.get(REFERENCE, [])
        if r.n > 1 and r.median_ms > 0
    }
    others = {
        kernel: [r for r in rows if r.n > 1 and r.median_ms > 0 and r.n in cub]
        for kernel, rows in runtime_series.items()
        if kernel != REFERENCE
    }
    fig, ax = single_panel()
    fig.suptitle(f"add: time relative to CUB on {device_names(runtime_series)}")
    draw_vs_n(
        ax,
        others,
        y=lambda r: r.median_ms / cub[r.n],
        ylabel="median time ÷ CUB's median time",
        reference=1.0,
    )
    cub_line = Line2D(
        [], [], linestyle="--", linewidth=1.5, color=NEUTRAL, label="CUB (ratio 1)"
    )
    add_legend(fig, others, [cub_line])
    save(fig, out / "vs-cub.png")

    fig = roofline_figure(gpu_series, "add", extent)
    save(fig, out / "roofline.png")


def blocks(n: float, tile: int) -> int:
    """How many blocks a scan of n elements takes at this tile size."""
    return -(-int(n) // tile)


def hand_off_ms(tiled: list[SweepRow]) -> float | None:
    """The time per hand-off (ms) that best fits time = blocks x hand-off,
    over the runs with at least CHAIN_BLOCKS blocks: the geometric mean of
    time / blocks, so a run counts the same at any N. None without such
    runs."""
    ratios = [
        s.row.median_ms / blocks(s.row.n, s.tile)
        for s in tiled
        if s.tile is not None and blocks(s.row.n, s.tile) >= CHAIN_BLOCKS
    ]
    return float(np.exp(np.mean(np.log(ratios)))) if ratios else None


def tile_sweep_figure(sweep: list[SweepRow]) -> Figure:
    """inter-block-scan's median time against tile size, one line per N.
    Each N's CUB and register-tiling times are horizontal lines in its
    colour, and the fitted hand-off model is drawn where it applies."""
    fig, ax = single_panel()
    device = device_names({"sweep": [s.row for s in sweep]})
    fig.suptitle(f"{SWEEP_KERNEL}, add: median time against tile size on {device}")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("tile size (elements per block, C = COARSE_FACTOR)")
    ax.set_ylabel("median time (ms)")
    add_runtime_note(fig)

    tiled = [s for s in sweep if s.kernel == SWEEP_KERNEL and s.tile is not None]
    if not tiled:
        no_data(ax, "tile sweep")
        return fig
    factors: dict[int, int] = {}  # tile size -> its COARSE_FACTOR
    for s in tiled:
        if s.tile is not None and s.factor is not None:
            factors[s.tile] = s.factor
    tiles = sorted(factors)
    hand_off = hand_off_ms(tiled)

    handles: list[Line2D] = []
    for i, n in enumerate(sorted({s.row.n for s in tiled})):
        color = f"C{i}"
        at = sorted((s for s in tiled if s.row.n == n), key=lambda s: s.tile or 0)
        errs = [runtime_error(s.row) for s in at]
        ax.errorbar(
            [s.tile for s in at],
            [s.row.median_ms for s in at],
            yerr=np.array([[down for down, _ in errs], [up for _, up in errs]]),
            fmt=f"{MARKERS[SWEEP_KERNEL]}-",
            markersize=6,
            linewidth=1.4,
            capsize=2,
            color=color,
            zorder=3,
        )
        handles.append(
            Line2D([], [], marker=MARKERS[SWEEP_KERNEL], color=color, label=f"N = {int(n):,}")
        )
        for kernel, style in SWEEP_REFERENCES.items():
            for s in sweep:
                if s.kernel == kernel and s.row.n == n:
                    ax.axhline(
                        s.row.median_ms, color=color, linestyle=style, linewidth=1, alpha=0.8
                    )
        fit = [tile for tile in tiles if blocks(n, tile) >= CHAIN_BLOCKS]
        if hand_off is not None and len(fit) >= 2:
            ax.plot(
                fit,
                [hand_off * blocks(n, tile) for tile in fit],
                linestyle="-.",
                linewidth=1,
                color=color,
                alpha=0.8,
            )

    for kernel, style in SWEEP_REFERENCES.items():
        handles.append(
            Line2D([], [], linestyle=style, color=NEUTRAL, label=f"{kernel}, same N")
        )
    if hand_off is not None:
        handles.append(
            Line2D(
                [],
                [],
                linestyle="-.",
                color=NEUTRAL,
                label=f"model: blocks × {hand_off * 1000:.2f} µs\n"
                f"(fitted where blocks ≥ {CHAIN_BLOCKS})",
            )
        )

    # One labelled tick per tile size swept, with its C under it, and a
    # little room either side so the end markers clear the frame.
    ax.set_xlim(tiles[0] / 1.4, tiles[-1] * 1.4)
    ax.set_xticks(tiles, [f"{tile:,}\nC={factors[tile]}" for tile in tiles])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _pos: f"{value:g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    fig.legend(handles=handles, loc="outside right center", fontsize=9)
    return fig


def crossover(points: list[tuple[float, float]]) -> float | None:
    """The smallest N from which every (N, ratio) point after it is below 1,
    or None if even the largest N isn't."""
    first: float | None = None
    for n, ratio in sorted(points, reverse=True):
        if ratio >= 1:
            break
        first = n
    return first


def coarsening_figure(sweep: list[SweepRow]) -> Figure:
    """register-tiling's median time over scan-scan-add's at the same N, one
    line per tile size. A dotted line in each colour marks the N at which that
    tile size first puts one tile on every SM."""
    fig, ax = single_panel()
    device = device_names({"sweep": [s.row for s in sweep]})
    fig.suptitle(
        f"{RT_SWEEP_KERNEL}, add: time relative to {RT_BASELINE} by tile size on {device}"
    )
    ax.set_xscale("log")
    ax.set_xlabel("N (elements)")
    ax.set_ylabel(f"median time ÷ {RT_BASELINE}'s median time (same run)")

    base = {
        s.row.n: s.row.median_ms
        for s in sweep
        if s.kernel == RT_BASELINE and s.row.median_ms > 0
    }
    factors = sorted(
        {
            s.factor
            for s in sweep
            if s.kernel == RT_SWEEP_KERNEL and s.factor is not None
        }
    )
    if not base or not factors:
        no_data(ax, "coarsening sweep")
        return fig
    ax.axhline(1.0, color=NEUTRAL, linestyle="--", linewidth=1.5)

    handles: list[Line2D] = []
    for i, factor in enumerate(factors):
        color = f"C{i}"
        at = sorted(
            (
                s
                for s in sweep
                if s.kernel == RT_SWEEP_KERNEL
                and s.factor == factor
                and s.row.n in base
                and s.row.median_ms > 0
            ),
            key=lambda s: s.row.n,
        )
        if not at:
            continue
        tile = factor * 256
        points = [(s.row.n, s.row.median_ms / base[s.row.n]) for s in at]
        ax.plot(
            [n for n, _ in points],
            [ratio for _, ratio in points],
            marker=MARKERS[RT_SWEEP_KERNEL],
            markersize=5,
            linewidth=1.4,
            color=color,
        )
        ax.axvline(SM_COUNT * tile, color=color, linestyle=":", linewidth=1)
        cross = crossover(points)
        if cross is None:
            when = "never stays faster"
        elif cross == points[0][0]:
            when = "faster at every N"
        else:
            when = f"faster from N = {int(cross):,}"
        print(f"{RT_SWEEP_KERNEL} C={factor} ({tile} per tile): {when}")
        handles.append(
            Line2D(
                [],
                [],
                marker=MARKERS[RT_SWEEP_KERNEL],
                color=color,
                label=f"C = {factor} ({tile:,}/tile): {when}",
            )
        )

    handles += [
        Line2D(
            [], [], linestyle="--", color=NEUTRAL, label=f"{RT_BASELINE} (ratio 1)"
        ),
        Line2D(
            [],
            [],
            linestyle=":",
            color=NEUTRAL,
            label=f"one tile per SM: N = {SM_COUNT} × tile",
        ),
    ]
    fig.legend(handles=handles, loc="outside right center", fontsize=9)
    return fig


def write_kernel_figures(
    kernel: str,
    rows: list[Row],
    ylim: tuple[float, float] | None,
    extent: tuple[float, float] | None,
) -> None:
    """<kernel>/: runtime, bandwidth, and roofline for that kernel alone, next to
    the implementation. The runtime figures share one y-range and the roofline
    figures share one N colour scale across kernels."""
    series = {kernel: rows}
    fig = runtime_figure(series, f"{kernel}, add", ylim)
    save(fig, Path(kernel) / "runtime.png")
    if machine_peaks(rows) is not None:
        fig = bandwidth_figure(series, f"{kernel}, add")
    else:
        fig = bandwidth_gbs_figure(series, f"{kernel}, add")
    save(fig, Path(kernel) / "bandwidth.png")
    fig = roofline_figure(series, f"{kernel}, add", extent)
    save(fig, Path(kernel) / "roofline.png")


def load_series(kernels: list[str]) -> dict[str, list[Row]]:
    """Load add rows from <kernel>/results.csv for each kernel that has them."""
    series: dict[str, list[Row]] = {}
    for kernel in kernels:
        rows = load_results(kernel)
        if rows is None:
            print(f"skipping {kernel}: no rows in {kernel}/{CSV_NAME}")
            continue
        adds = [row for row in rows if row.op == OP]
        if not adds:
            print(f"skipping {kernel}: no {OP} rows in {kernel}/{CSV_NAME}")
            continue
        series[kernel] = adds
    return series


def main() -> int:
    """Graph every CSV that exists. 0 if anything was drawn, 1 if none was."""
    gpu_series = load_series(ALL_KERNELS)
    runtime_series = load_series(RUNTIME_KERNELS)
    solo = load_series(SOLO_KERNELS)
    combined = {**runtime_series, **solo}

    if combined:
        # One N colour scale for the roofline, and one time scale for the
        # per-kernel runtime figures, so figures of different kernels compare.
        extent = n_extent(combined)
        ylim = runtime_limits(combined)
        if gpu_series or runtime_series:
            write_shared_figures(gpu_series, runtime_series, extent)
        for kernel, rows in combined.items():
            write_kernel_figures(kernel, rows, ylim, extent)
    else:
        print(f"no {OP} rows in any {CSV_NAME} file")

    sweep = load_sweep(SWEEP_CSV)
    if sweep is not None:
        Path(GRAPH_DIR).mkdir(parents=True, exist_ok=True)
        save(tile_sweep_figure(sweep), Path(GRAPH_DIR) / "tile-sweep.png")
    else:
        print(f"skipping the tile sweep: no {OP} rows in {SWEEP_CSV}")

    rt_sweep = load_sweep(RT_SWEEP_CSV)
    if rt_sweep is not None:
        Path(GRAPH_DIR).mkdir(parents=True, exist_ok=True)
        save(
            coarsening_figure(rt_sweep),
            Path(GRAPH_DIR) / "register-tiling-sweep.png",
        )
    else:
        print(f"skipping the coarsening sweep: no {OP} rows in {RT_SWEEP_CSV}")

    if not combined and sweep is None and rt_sweep is None:
    if not combined and sweep is None:
        print("nothing to graph")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
