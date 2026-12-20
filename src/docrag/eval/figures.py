"""Report figures (matplotlib, Agg backend, deterministic output).

Design rules followed (see the dataviz method): one hue for a single measure, a fixed
categorical order for reference lines, a single-hue sequential ramp for the heatmap, thin
marks, recessive grid, legend whenever more than one series is drawn, no dual axes, values
rendered in text colours rather than series colours.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

# matplotlib reads MPLBACKEND when it is imported and raises on a backend it does not know.
# Kaggle's notebook exports module://matplotlib_inline.backend_inline, which the project
# environment does not have: Session B run 4's report step failed there (2026-12-20, D66).
# The report only draws to files, so the backend is Agg before the import, whatever is set.
os.environ["MPLBACKEND"] = "Agg"

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from docrag.schemas import CATEGORIES

# Validated reference palette (light surface).
SERIES_1 = "#2a78d6"  # blue
SERIES_2 = "#eb6834"  # orange
SERIES_3 = "#1baf7a"  # aqua
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e6e5e1"
SURFACE = "#fcfcfb"
SEQ_RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
SEQ_CMAP = LinearSegmentedColormap.from_list("docrag_blue", SEQ_RAMP)

FACTOR_ORDER = [
    "baseline",
    "base",
    "chunking",
    "table_repr",
    "chart_handling",
    "embedder",
    "retrieval_mode",
    "reranker",
    "query_transform",
    "pipeline",
    "top_k",
    "generator",
]

plt.rcParams.update(
    {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "axes.edgecolor": GRID,
        "axes.labelcolor": TEXT_SECONDARY,
        "xtick.color": TEXT_SECONDARY,
        "ytick.color": TEXT_SECONDARY,
        "text.color": TEXT_PRIMARY,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 9,
        "svg.hashsalt": "docrag",
        "path.simplify": False,
    }
)


def _val(x: Any) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return float("nan")
    return v


def _ordered(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    def key(r: dict[str, Any]) -> tuple[int, str]:
        f = r.get("arm_factor") or ""
        return (FACTOR_ORDER.index(f) if f in FACTOR_ORDER else 99, r.get("run_name") or "")

    return sorted(runs, key=key)


def _save(fig: plt.Figure, out: Path, stem: str) -> list[Path]:
    paths = []
    for ext in ("png", "svg"):
        p = out / f"{stem}.{ext}"
        fig.savefig(
            p,
            dpi=150,
            bbox_inches="tight",
            metadata={"Date": None} if ext == "svg" else {"Software": None},
        )
        paths.append(p)
    plt.close(fig)
    return paths


def fig_accuracy_by_arm(
    runs: list[dict[str, Any]], out: Path, metric: str = "accuracy", stem: str = "accuracy_by_arm"
) -> list[Path]:
    runs = _ordered(runs)
    names = [f"{r['run_name']}  [{r['arm_factor']}]" for r in runs]
    vals = [_val(r["metrics"].get(metric)) for r in runs]
    base = next(
        (_val(r["metrics"].get(metric)) for r in runs if r["arm_factor"] == "base"), float("nan")
    )
    naive = next(
        (_val(r["metrics"].get(metric)) for r in runs if r["arm_factor"] == "baseline"),
        float("nan"),
    )
    h = max(3.0, 0.28 * len(runs) + 1.2)
    fig, ax = plt.subplots(figsize=(8, h))
    y = range(len(runs))
    ax.barh(list(y), vals, color=SERIES_1, height=0.55, edgecolor=SURFACE, linewidth=1.0)
    ax.set_yticks(list(y))
    ax.set_yticklabels(names)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel(metric)
    handles = []
    if not math.isnan(base):
        handles.append(
            ax.axvline(
                base,
                color=TEXT_SECONDARY,
                linestyle="--",
                linewidth=1.2,
                label=f"base config ({base:.2f})",
            )
        )
    if not math.isnan(naive):
        handles.append(
            ax.axvline(
                naive,
                color=SERIES_2,
                linestyle=":",
                linewidth=1.4,
                label=f"naive baseline ({naive:.2f})",
            )
        )
    ax.grid(axis="y", visible=False)
    ax.set_title(
        f"{metric} by ablation arm (one factor varied per arm)", loc="left", color=TEXT_PRIMARY
    )
    if handles:
        ax.legend(handles=handles, loc="lower right", frameon=False)
    return _save(fig, out, stem)


def fig_category_heatmap(
    runs: list[dict[str, Any]],
    out: Path,
    metric: str = "accuracy",
    stem: str = "accuracy_by_category_heatmap",
) -> list[Path]:
    runs = _ordered(runs)
    cats = [c for c in CATEGORIES if any(c in r["per_category"] for r in runs)]
    data = [[_val(r["per_category"].get(c, {}).get(metric)) for c in cats] for r in runs]
    fig, ax = plt.subplots(figsize=(1.3 * len(cats) + 3, 0.32 * len(runs) + 1.5))
    im = ax.imshow(data, cmap=SEQ_CMAP, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(cats)))
    ax.set_xticklabels(cats, rotation=30, ha="right")
    ax.set_yticks(range(len(runs)))
    ax.set_yticklabels([f"{r['run_name']}  [{r['arm_factor']}]" for r in runs])
    ax.grid(False)
    for i, row in enumerate(data):
        for j, v in enumerate(row):
            if not math.isnan(v):
                ax.text(
                    j,
                    i,
                    f"{v:.2f}",
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="#ffffff" if v > 0.55 else TEXT_PRIMARY,
                )
    ax.set_title(f"{metric} by question category", loc="left", color=TEXT_PRIMARY)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.outline.set_visible(False)
    return _save(fig, out, stem)


def fig_factor_panels(
    runs: list[dict[str, Any]], out: Path, metric: str = "accuracy", stem: str = "factor_panels"
) -> list[Path]:
    runs = _ordered(runs)
    base = next((r for r in runs if r["arm_factor"] == "base"), None)
    factors = [
        f
        for f in FACTOR_ORDER
        if f not in ("base", "baseline") and any(r["arm_factor"] == f for r in runs)
    ]
    if not factors:
        return []
    ncol = 3
    nrow = math.ceil(len(factors) / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(11, 2.4 * nrow), squeeze=False)
    for k, factor in enumerate(factors):
        ax = axes[k // ncol][k % ncol]
        group = ([base] if base else []) + [r for r in runs if r["arm_factor"] == factor]
        names = [r["run_name"] for r in group]
        vals = [_val(r["metrics"].get(metric)) for r in group]
        colors = [TEXT_SECONDARY if r["arm_factor"] == "base" else SERIES_1 for r in group]
        ax.bar(range(len(group)), vals, color=colors, width=0.6, edgecolor=SURFACE)
        ax.set_xticks(range(len(group)))
        ax.set_xticklabels(names, rotation=25, ha="right", fontsize=7)
        ax.set_ylim(0, 1)
        ax.set_title(factor, loc="left", fontsize=9)
        ax.grid(axis="x", visible=False)
    for k in range(len(factors), nrow * ncol):
        axes[k // ncol][k % ncol].axis("off")
    fig.suptitle(f"{metric} per factor (grey = base config)", x=0.01, ha="left", color=TEXT_PRIMARY)
    fig.tight_layout()
    return _save(fig, out, stem)


def fig_retrieval_vs_accuracy(
    runs: list[dict[str, Any]], out: Path, stem: str = "retrieval_vs_accuracy"
) -> list[Path]:
    runs = _ordered(runs)
    xs = [_val(r["metrics"].get("element_recall@5")) for r in runs]
    ys = [_val(r["metrics"].get("accuracy")) for r in runs]
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.scatter(xs, ys, s=36, color=SERIES_1, edgecolor=SURFACE, linewidth=1.0, zorder=3)
    for r, x, y in zip(runs, xs, ys, strict=True):
        if not (math.isnan(x) or math.isnan(y)):
            ax.annotate(
                r["run_name"],
                (x, y),
                fontsize=6,
                color=TEXT_SECONDARY,
                xytext=(3, 3),
                textcoords="offset points",
            )
    ax.set_xlabel("element recall@5")
    ax.set_ylabel("accuracy")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title("Retrieval recall vs end-to-end accuracy", loc="left", color=TEXT_PRIMARY)
    return _save(fig, out, stem)


def fig_chart_hallucination(
    rows: list[dict[str, Any]], out: Path, stem: str = "chart_hallucination_by_type"
) -> list[Path]:
    """rows: aggregated per chart_type with keys chart_type, n_charts, hallucination_rate, within_tol_rate."""
    if not rows:
        return []
    rows = sorted(rows, key=lambda r: (-_val(r.get("hallucination_rate")), r["chart_type"]))
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(rows) + 1.5))
    y = range(len(rows))
    ax.barh(
        list(y),
        [_val(r.get("hallucination_rate")) for r in rows],
        color=SERIES_2,
        height=0.5,
        edgecolor=SURFACE,
        label="numeric hallucination rate",
    )
    ax.set_yticks(list(y))
    ax.set_yticklabels([f"{r['chart_type']} (n={r['n_charts']})" for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("share of read values outside tolerance or fabricated")
    ax.grid(axis="y", visible=False)
    ax.set_title(
        "VLM chart-reading hallucination rate by chart type", loc="left", color=TEXT_PRIMARY
    )
    return _save(fig, out, stem)


def render_all_figures(runs: list[dict[str, Any]], out: Path) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    written += fig_accuracy_by_arm(runs, out)
    written += fig_accuracy_by_arm(
        runs, out, metric="element_recall@5", stem="element_recall5_by_arm"
    )
    written += fig_category_heatmap(runs, out)
    written += fig_category_heatmap(
        runs, out, metric="element_recall@5", stem="element_recall5_by_category_heatmap"
    )
    written += fig_factor_panels(runs, out)
    written += fig_retrieval_vs_accuracy(runs, out)
    return written
