"""Chart ground-truth labeling and VLM numeric-hallucination measurement.

``sample_charts`` picks up to N figure elements with a VLM ``data_table`` (stratified by chart
type, seeded). ``run_labeling`` opens each crop and asks the human, row by row, to confirm or
correct the VLM's values. ``score_labels`` computes, per chart and per chart type:

* ``within_tol``  - |vlm - truth| <= tol * |truth| (default 2%) or both non-numeric and equal
* ``wrong``       - numeric but outside tolerance
* ``fabricated``  - VLM row/value with no counterpart in the chart
* ``missing``     - chart value the VLM did not produce

hallucination_rate = (wrong + fabricated) / (values compared + fabricated)
"""

from __future__ import annotations

import json
import random
import re
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

from rich.panel import Panel
from rich.prompt import Prompt

from docrag.config import REPO_ROOT, PipelineConfig, get_settings
from docrag.eval import results_db
from docrag.eval.metrics import parse_numbers
from docrag.eval.review_cli import open_image
from docrag.ingest.pipeline import load_parsed_corpus
from docrag.schemas import Element, ElementType, ParsedDocument
from docrag.utils.logging import get_console

console = get_console()
CHART_TYPES = [
    "simple_bar",
    "grouped_bar",
    "stacked_bar",
    "line",
    "dual_axis",
    "pie",
    "scatter",
    "area",
    "waterfall",
]


def sample_charts(parsed_docs: list[ParsedDocument], n: int = 40, seed: int = 42) -> list[Element]:
    by_type: dict[str, list[Element]] = defaultdict(list)
    for pd in parsed_docs:
        for e in pd.elements:
            if (
                e.type == ElementType.FIGURE
                and e.figure
                and e.figure.data_table
                and e.figure.chart_type in CHART_TYPES
            ):
                by_type[e.figure.chart_type].append(e)
    rng = random.Random(seed)
    for lst in by_type.values():
        rng.shuffle(lst)
    out: list[Element] = []
    # round-robin over chart types so rare types are represented
    types = sorted(by_type)
    i = 0
    while len(out) < n and any(by_type.values()):
        t = types[i % len(types)]
        i += 1
        if by_type[t]:
            out.append(by_type[t].pop())
    return out


def _num(s: str) -> float | None:
    nums = parse_numbers(s)
    return nums[-1] if nums else None


def compare_tables(
    vlm: list[list[str]], truth: list[list[str]], tol: float = 0.02
) -> dict[str, Any]:
    """Cell-wise comparison of the value columns (everything after the label column)."""
    within = wrong = fabricated = missing = 0
    errs: list[float] = []
    # First row of each table is the header; only body rows carry values.
    truth_rows = {r[0].strip().lower(): r[1:] for r in truth[1:] if r}
    vlm_rows = {r[0].strip().lower(): r[1:] for r in vlm[1:] if r}
    for label, vals in vlm_rows.items():
        if label in truth_rows:
            tv = truth_rows[label]
            for j, v in enumerate(vals):
                t = tv[j] if j < len(tv) else None
                if t is None or not str(t).strip():
                    fabricated += int(bool(str(v).strip()))
                    continue
                vn, tn = _num(str(v)), _num(str(t))
                if vn is None or tn is None:
                    if str(v).strip().lower() == str(t).strip().lower():
                        within += 1
                    else:
                        wrong += 1
                    continue
                err = abs(vn - tn) / (abs(tn) if tn else 1.0)
                errs.append(err)
                if err <= tol:
                    within += 1
                else:
                    wrong += 1
        else:
            fabricated += sum(1 for v in vals if str(v).strip())
    for label, vals in truth_rows.items():
        if label not in vlm_rows:
            missing += sum(1 for v in vals if str(v).strip())
    compared = within + wrong
    return {
        "n_values": compared,
        "n_within_tol": within,
        "n_wrong": wrong,
        "n_fabricated": fabricated,
        "n_missing": missing,
        "mean_abs_rel_err": round(sum(errs) / len(errs), 4) if errs else None,
        "hallucination_rate": round((wrong + fabricated) / (compared + fabricated), 4)
        if compared + fabricated
        else None,
    }


def load_labels(path: Path) -> dict[str, dict[str, Any]]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def save_labels(path: Path, labels: dict[str, dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(labels, indent=1), encoding="utf-8")


def _parse_row(s: str) -> list[str]:
    return [c.strip() for c in re.split(r"\s*[|,]\s*", s.strip()) if c.strip() or True]


def run_labeling(
    cfg: PipelineConfig,
    n: int = 40,
    labeler: str = "human",
    ask: Callable[..., str] | None = None,
    opener: Callable[[Path], None] | None = None,
    labels_path: Path | None = None,
    parsed_docs: list[ParsedDocument] | None = None,
    stub: bool = False,
) -> dict[str, dict[str, Any]]:
    settings = get_settings()
    labels_path = labels_path or (settings.eval_dir / "chart_labels.json")
    ask = ask or (lambda prompt, **kw: Prompt.ask(prompt, **kw))
    opener = opener or open_image
    docs = parsed_docs if parsed_docs is not None else load_parsed_corpus(cfg, stub=stub)
    charts = sample_charts(docs, n, cfg.run.seed)
    labels = load_labels(labels_path)
    pending = [e for e in charts if e.element_id not in labels]
    console.print(
        f"{len(charts)} charts sampled, {len(pending)} pending. Per row: Enter = VLM row is correct, type corrected values (comma/pipe separated), 'x' = row is not in the chart. After rows: '+' adds a missing row, 'q' quits."
    )
    for i, e in enumerate(pending, start=1):
        assert e.figure is not None
        crop = Path(e.image_path or "")
        crop = crop if crop.is_absolute() else REPO_ROOT / crop
        if crop.exists():
            opener(crop)
        table = e.figure.data_table
        head = table[0] if table else []
        console.print(
            Panel(
                f"[bold]{e.element_id}[/bold] ({e.figure.chart_type}) {e.figure.title or ''}\nunits: {e.figure.units or '-'}\nheader: {head}",
                title=f"[{i}/{len(pending)}]",
                border_style="blue",
            )
        )
        truth: list[list[str]] = [list(head)] if head else []
        quit_now = False
        for row in table[1:]:
            ans = ask(f"row {row} ->", default="")
            if ans.strip().lower() == "q":
                quit_now = True
                break
            if ans.strip().lower() == "x":
                continue
            truth.append(list(row) if not ans.strip() else [row[0], *_parse_row(ans)])
        if quit_now:
            break
        while True:
            extra = ask("missing row? ('+ label, v1, v2' or Enter to finish)", default="")
            if not extra.strip().startswith("+"):
                break
            truth.append(_parse_row(extra.strip()[1:]))
        labels[e.element_id] = {
            "doc_id": e.doc_id,
            "chart_type": e.figure.chart_type,
            "vlm_table": table,
            "truth_table": truth,
            "labeled_by": labeler,
            "notes": "",
        }
        save_labels(labels_path, labels)
    save_labels(labels_path, labels)
    return labels


def score_labels(
    labels: dict[str, dict[str, Any]], tol: float = 0.02
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    per_chart = []
    for eid, lab in labels.items():
        s = compare_tables(lab["vlm_table"], lab["truth_table"], tol)
        per_chart.append(
            {
                "element_id": eid,
                "doc_id": lab["doc_id"],
                "chart_type": lab["chart_type"],
                "labeled_by": lab.get("labeled_by", ""),
                "notes": lab.get("notes", ""),
                **s,
            }
        )
    agg: dict[str, dict[str, float]] = defaultdict(
        lambda: {
            "n_charts": 0,
            "n_values": 0,
            "n_within_tol": 0,
            "n_wrong": 0,
            "n_fabricated": 0,
            "n_missing": 0,
            "errs": 0.0,
            "n_errs": 0,
        }
    )
    for c in per_chart:
        a = agg[c["chart_type"]]
        a["n_charts"] += 1
        for k in ("n_values", "n_within_tol", "n_wrong", "n_fabricated", "n_missing"):
            a[k] += c[k]
        if c["mean_abs_rel_err"] is not None:
            a["errs"] += c["mean_abs_rel_err"] * max(1, c["n_values"])
            a["n_errs"] += max(1, c["n_values"])
    rows = []
    for ct, a in sorted(agg.items()):
        denom = a["n_values"] + a["n_fabricated"]
        rows.append(
            {
                "chart_type": ct,
                "n_charts": int(a["n_charts"]),
                "n_values": int(a["n_values"]),
                "within_tol_rate": round(a["n_within_tol"] / a["n_values"], 3)
                if a["n_values"]
                else None,
                "hallucination_rate": round((a["n_wrong"] + a["n_fabricated"]) / denom, 3)
                if denom
                else None,
                "fabricated_rate": round(a["n_fabricated"] / denom, 3) if denom else None,
                "missing_rate": round(a["n_missing"] / (a["n_values"] + a["n_missing"]), 3)
                if a["n_values"] + a["n_missing"]
                else None,
                "mean_abs_rel_err": round(a["errs"] / a["n_errs"], 4) if a["n_errs"] else None,
            }
        )
    return per_chart, rows


def write_results(
    labels: dict[str, dict[str, Any]],
    tol: float = 0.02,
    db_path: Path | None = None,
    out_dir: Path | None = None,
) -> Path:
    per_chart, rows = score_labels(labels, tol)
    con = results_db.connect(db_path)
    try:
        con.execute("DELETE FROM chart_hallucination")
        for c in per_chart:
            con.execute(
                "INSERT INTO chart_hallucination VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    c["element_id"],
                    c["doc_id"],
                    c["chart_type"],
                    c["n_values"],
                    c["n_within_tol"],
                    c["n_missing"],
                    c["n_fabricated"],
                    c["mean_abs_rel_err"],
                    c["labeled_by"],
                    c["notes"],
                ],
            )
    finally:
        con.close()
    out_dir = out_dir or (get_settings().results_dir / "tables")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "chart_hallucination.json").write_text(
        json.dumps({"tolerance": tol, "by_type": rows, "per_chart": per_chart}, indent=2),
        encoding="utf-8",
    )
    headers = [
        "chart_type",
        "n_charts",
        "n_values",
        "within_tol_rate",
        "hallucination_rate",
        "fabricated_rate",
        "missing_rate",
        "mean_abs_rel_err",
    ]
    md = [
        "# VLM chart-reading hallucination by chart type",
        "",
        f"Tolerance: {tol:.0%} relative. hallucination_rate = (wrong + fabricated) / (compared + fabricated).",
        "",
        "| " + " | ".join(headers) + " |",
        "|" + "---|" * len(headers),
    ]
    for r in rows:
        md.append("| " + " | ".join("-" if r[h] is None else str(r[h]) for h in headers) + " |")
    (out_dir / "chart_hallucination.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    try:
        from docrag.eval.figures import fig_chart_hallucination

        fig_chart_hallucination(rows, get_settings().results_dir / "figures")
    except Exception:
        pass
    return out_dir / "chart_hallucination.md"
