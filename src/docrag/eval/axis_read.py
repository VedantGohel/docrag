"""Score the VLM's axis-read chart values against the filing's own data table (no API calls).

Charts that print their values were checked by hand (``docrag chart-label``). Most line charts
in the corpus print none: they are five-year cumulative shareholder-return graphs, and the VLM
reads their values off the axis, marking each such value with ``~``. Most of those graphs sit
next to a table of the exact values in the same filing, so the table is the ground truth.

Matching, per chart:

* table: a TABLE element of the same filing within ``window`` pages whose first period equals
  the chart's first period (both are the base, indexed to 100). Of those, the one with the
  most matched series x periods wins; ties go to the nearest page. So a five-year graph gets
  the five-year table, not the ten-year one that shares its later years.
* periods: the year of each x label and table header (and the month, when both give one).
  A label such as ``9/28/18`` matches ``September 2018``; ``Dec-18`` matches ``12/18``. A
  header that names several years (a parser artefact on merged headers) takes the next year in
  sequence when every other column runs one year apart from the base; the chart is noted.
* series: by name (case, punctuation, footnote marks and words such as "Inc", "Index",
  "Corporation" ignored; best one-to-one match with token overlap >= 0.75), except where the
  crop has no legend and the VLM named the lines by style ("Black line", "Circle Marker"). For
  those, LEGEND_MAPS gives the style -> series key as printed on the filing page next to the
  chart.

Only the VLM's ``~`` values are scored; the base period (100 on both sides) is left out and
counted, as are any values without ``~``.
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any, cast

from docrag.eval.metrics import parse_numbers
from docrag.schemas import Element, ElementType, ParsedDocument

# The legend keys printed on the filing page beside each graph whose crop has no legend, read
# from the rendered page. VLM style label (normalised by _style) -> filing table row.
_JNJ = {
    "red": "Johnson & Johnson",
    "black": "S&P 500 Index",
    "dark grey": "S&P Pharmaceutical Index",
    "light grey": "S&P Healthcare Equipment Index",
}
_CSCO = {
    "square": "Cisco Systems, Inc.",
    "triangle": "S&P 500",
    "circle": "S&P Information Technology",
}
LEGEND_MAPS: dict[str, dict[str, str]] = {
    "JNJ_2023:p123:figure0": _JNJ,
    "JNJ_2023:p125:figure0": _JNJ,
    "JNJ_2024:p121:figure0": _JNJ,
    "JNJ_2024:p122:figure0": _JNJ,
    "JNJ_2025:p121:figure0": _JNJ,
    "JNJ_2025:p122:figure1": _JNJ,
    "CSCO_2024:p33:figure0": _CSCO,
    "CSCO_2025:p32:figure0": _CSCO,
    "UNH_2023:p26:figure0": {
        "triangle": "S&P 500 Index",
        "circle": "Dow Jones US Industrial Average",
    },
}
_STYLES = ["dark grey", "light grey", "black", "red", "circle", "triangle", "square"]

_MONTHS = {
    m: i
    for i, m in enumerate(
        ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1
    )
}
_MONTH_RE = re.compile(r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?", re.I)
_YEAR_RE = re.compile(r"(?<![\d.$])((?:19|20)\d\d)(?![\d.])")
_NAME_STOP = {"the", "inc", "index", "corporation", "corp", "company", "co", "ltd", "plc"}

Period = tuple[int, int | None]  # (year, month or None)
AMBIGUOUS = "ambiguous"


def parse_period(cell: str) -> Period | str | None:
    """(year, month) for a date-like label, AMBIGUOUS for a cell naming several years, else None."""
    s = cell.strip()
    if not s or s.startswith("$"):
        return None
    m = re.fullmatch(r"(\d{1,2})/(\d{1,2})/(\d{2}|\d{4})", s)  # 9/28/18, 1/27/2019
    if m:
        y = int(m.group(3))
        return (y + 2000 if y < 100 else y, int(m.group(1)))
    m = re.fullmatch(r"(\d{1,2})/(\d{2})", s)  # 12/18
    if m and 1 <= int(m.group(1)) <= 12:
        return (2000 + int(m.group(2)), int(m.group(1)))
    m = re.fullmatch(r"([A-Za-z]{3})[a-z]*\.?[- ](\d{2})", s)  # Dec-18
    if m and m.group(1).lower() in _MONTHS:
        return (2000 + int(m.group(2)), _MONTHS[m.group(1).lower()])
    dash = re.search(r"-\s*((?:19|20)\d\d)\s*$", s)  # "... through June 30 - 2018"
    years = [dash.group(1)] if dash else sorted(set(_YEAR_RE.findall(s)))
    if not years:
        return None
    if len(years) > 1:
        return AMBIGUOUS
    mm = _MONTH_RE.search(s)
    return (int(years[0]), _MONTHS[mm.group(1).lower()] if mm else None)


def same_period(a: Period, b: Period) -> bool:
    return a[0] == b[0] and (a[1] is None or b[1] is None or a[1] == b[1])


def _norm_name(s: str) -> str:
    s = re.sub(r"\(\d+\)|\*", " ", s.lower()).replace("&", " ").replace("'", "")
    return " ".join(t for t in re.split(r"[^a-z0-9]+", s) if t and t not in _NAME_STOP)


def name_score(a: str, b: str) -> float:
    na, nb = _norm_name(a), _norm_name(b)
    if na == nb:
        return 1.0
    ta, tb = set(na.split()), set(nb.split())
    return len(ta & tb) / len(ta | tb) if ta | tb else 0.0


def _style(label: str) -> str | None:
    s = label.lower().replace("gray", "grey")
    return next((k for k in _STYLES if k in s), None)


def _md_rows(md: str) -> list[list[str]]:
    rows = []
    for line in md.splitlines():
        line = line.strip()
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if all(re.fullmatch(r":?-{3,}:?", c) for c in cells if c) and any(cells):
            continue
        rows.append(cells)
    return rows


def _periods_in(cells: list[str]) -> dict[int, Period | str]:
    return {j: p for j, c in enumerate(cells) if (p := parse_period(c)) is not None}


def _repair(found: dict[int, Period | str]) -> tuple[dict[int, Period], bool]:
    """Fill AMBIGUOUS header cells by sequence when the others run one year apart."""
    known = {j: p for j, p in found.items() if not isinstance(p, str)}
    amb = [j for j, p in found.items() if isinstance(p, str)]
    if not amb or not known:
        return known, False
    cols = sorted(found)
    first = min(known)
    y0 = known[first][0] - cols.index(first)
    if all(p[0] == y0 + cols.index(j) for j, p in known.items()):
        return {j: known.get(j, (y0 + cols.index(j), None)) for j in cols}, True
    return known, False


def parse_return_table(md: str) -> dict[str, Any] | None:
    """{periods: [(label, Period)], series: {row label: [cell per period]}, repaired: bool}.

    Handles series-in-rows (periods across the header), series-in-columns (periods down the
    first column) and a header row that is not the first row."""
    rows = _md_rows(md)
    if not rows:
        return None
    # periods across a row
    best_h, best = -1, cast(dict[int, Period | str], {})
    for i, r in enumerate(rows):
        f = _periods_in(r[1:])
        if len(f) > len(best):
            best_h, best = i, {j + 1: p for j, p in f.items()}
    # periods down the first column
    down = {i: p for i, r in enumerate(rows) if r and (p := parse_period(r[0])) is not None}
    if len(down) > len(best) and len(down) >= 3:
        head_i = min(down) - 1
        if head_i < 0:
            return None
        head = rows[head_i]
        periods_d, repaired = _repair(down)
        order = sorted(periods_d)
        series_d: dict[str, list[str]] = {}
        for j, name in enumerate(head):
            if j == 0 or not name:
                continue
            series_d[name] = [rows[i][j] if j < len(rows[i]) else "" for i in order]
        return {
            "periods": [(rows[i][0], periods_d[i]) for i in order],
            "series": series_d,
            "repaired": repaired,
        }
    if len(best) < 3:
        return None
    periods, repaired = _repair(best)
    cols = sorted(periods)
    series: dict[str, list[str]] = {}
    for r in rows[best_h + 1 :]:
        if not r or not r[0]:
            continue
        vals = [r[j] if j < len(r) else "" for j in cols]
        if any(parse_numbers(v) for v in vals):
            series[r[0]] = vals
    head_row = rows[best_h]
    return {
        "periods": [(head_row[j], periods[j]) for j in cols],
        "series": series,
        "repaired": repaired,
    }


def _num(s: str) -> float | None:
    nums = parse_numbers(s.replace("~", ""))
    return nums[0] if nums else None


def match_series(
    vlm_names: list[str], table_names: list[str], legend: dict[str, str] | None
) -> dict[str, tuple[str, str]]:
    """VLM series -> (table row, 'legend' | 'name'), one-to-one."""
    out: dict[str, tuple[str, str]] = {}
    taken: set[str] = set()
    if legend:
        for v in vlm_names:
            key = _style(v)
            want = legend.get(key) if key else None
            row = next((t for t in table_names if want and _norm_name(t) == _norm_name(want)), None)
            if row and row not in taken:
                out[v] = (row, "legend")
                taken.add(row)
    pairs = sorted(
        (
            (name_score(v, t), i, k, v, t)
            for i, v in enumerate(vlm_names)
            if v not in out
            for k, t in enumerate(table_names)
            if t not in taken
        ),
        key=lambda x: (-x[0], x[1], x[2]),
    )
    for score, _, _, v, t in pairs:
        if score < 0.75 or v in out or t in taken:
            continue
        out[v] = (t, "name")
        taken.add(t)
    return out


def _vlm_periods(table: list[list[str]]) -> list[Period | None]:
    out: list[Period | None] = []
    for r in table[1:]:
        p = parse_period(r[0]) if r else None
        out.append(p if isinstance(p, tuple) else None)
    return out


def score_chart(chart: Element, tables: list[Element], window: int = 2) -> dict[str, Any]:
    """Match one axis-read chart to its return table and score its ``~`` values."""
    assert chart.figure is not None
    vt = chart.figure.data_table
    res: dict[str, Any] = {
        "element_id": chart.element_id,
        "doc_id": chart.doc_id,
        "page": chart.page,
        "status": "unmeasured",
        "reason": "",
        "values": [],
        "notes": [],
    }
    found = _vlm_periods(vt)
    vper = [p for p in found if p is not None]
    if len(vt) < 3 or len(vper) != len(found) or len(set(vper)) != len(vper):
        res["reason"] = "chart x labels are not distinct dates"
        return res
    vnames = list(vt[0][1:])
    legend = LEGEND_MAPS.get(chart.element_id)
    near = [t for t in tables if abs(t.page - chart.page) <= window and t.table_markdown]
    cands = [m for t in near if (m := _match_table(t, vper, vnames, legend)) is not None]
    scored = [m for m in cands if m["cells"]]
    if not scored:
        res["reason"] = (
            f"a table within {window} pages starts at the chart's base period, but no series matched"
            if cands
            else f"no table of the chart's values within {window} pages "
            f"({len(near)} other table(s) nearby)"
        )
        return res
    best = max(scored, key=lambda m: (m["cells"], -abs(m["table"].page - chart.page)))
    table, parsed, smap, col_of = best["table"], best["parsed"], best["smap"], best["col_of"]
    res.update(
        status="scored",
        table_id=table.element_id,
        table_page=table.page,
        series_matched=len(smap),
        series_in_chart=len(vnames),
        unmatched_series=[v for v in vnames if v not in smap],
        periods_matched=len(col_of),
        periods_in_chart=len(vper),
        match="legend" if any(m == "legend" for _, m in smap.values()) else "name",
    )
    if parsed["repaired"]:
        res["notes"].append("table column years inferred from column order")
    res.update(_score_cells(chart, vnames, parsed, smap, col_of))
    return res


def _match_table(
    t: Element, vper: list[Period], vnames: list[str], legend: dict[str, str] | None
) -> dict[str, Any] | None:
    """The table's period and series match to the chart, or None unless it starts at the
    chart's base period."""
    parsed = parse_return_table(t.table_markdown or "")
    if not parsed or not parsed["periods"] or not same_period(vper[0], parsed["periods"][0][1]):
        return None
    col_of: dict[int, int] = {}
    for i, vp in enumerate(vper):
        hits = [j for j, (_, tp) in enumerate(parsed["periods"]) if same_period(vp, tp)]
        if len(hits) == 1:
            col_of[i] = hits[0]
    smap = match_series(vnames, list(parsed["series"]), legend)
    return {
        "table": t,
        "parsed": parsed,
        "smap": smap,
        "col_of": col_of,
        "cells": len(col_of) * len(smap),
    }


def _score_cells(
    chart: Element,
    vnames: list[str],
    parsed: dict[str, Any],
    smap: dict[str, tuple[str, str]],
    col_of: dict[int, int],
) -> dict[str, Any]:
    assert chart.figure is not None
    values: list[dict[str, Any]] = []
    n_base = n_plain = n_unparsed = 0
    for i, row in enumerate(chart.figure.data_table[1:]):
        j = col_of.get(i)
        if j is None:
            continue
        for k, vname in enumerate(vnames):
            if vname not in smap:
                continue
            raw = row[k + 1] if k + 1 < len(row) else ""
            trow, how = smap[vname]
            v, t = _num(raw), _num(parsed["series"][trow][j])
            if j == 0:
                n_base += 1
            elif "~" not in raw:
                n_plain += 1
            elif v is None or t is None or t == 0:
                n_unparsed += 1
            else:
                values.append(
                    {
                        "element_id": chart.element_id,
                        "page": chart.page,
                        "period": row[0],
                        "table_period": parsed["periods"][j][0],
                        "series": vname,
                        "table_series": trow,
                        "series_match": how,
                        "vlm": v,
                        "filing": t,
                        "abs_rel_err": round(abs(v - t) / abs(t), 5),
                    }
                )
    return {
        "values": values,
        "n_base_excluded": n_base,
        "n_untilded_excluded": n_plain,
        "n_unparsed": n_unparsed,
    }


def score_axis_read(
    docs: list[ParsedDocument], chart_ids: list[str], window: int = 2
) -> list[dict[str, Any]]:
    by_doc = {d.doc.doc_id: d for d in docs}
    out = []
    for eid in chart_ids:
        doc = by_doc[eid.split(":")[0]]
        chart = next(e for e in doc.elements if e.element_id == eid)
        tables = [e for e in doc.elements if e.type == ElementType.TABLE]
        out.append(score_chart(chart, tables, window))
    return out


def is_axis_read(e: Element) -> bool:
    """A line chart whose values the VLM read off the axis: '~' on most non-base values."""
    if not (e.figure and e.figure.data_table and e.figure.chart_type == "line"):
        return False
    vals = [c for r in e.figure.data_table[2:] for c in r[1:] if c.strip()]
    return bool(vals) and sum("~" in c for c in vals) >= 0.5 * len(vals)


def summarise(results: list[dict[str, Any]], tol: float = 0.02) -> dict[str, Any]:
    vals = [v for r in results for v in r["values"]]
    errs = [v["abs_rel_err"] for v in vals]
    scored = [r for r in results if r["status"] == "scored" and r["values"]]
    return {
        "tolerance": tol,
        "charts_axis_read": len(results),
        "charts_scored": len(scored),
        "charts_unmeasured": len(results) - len(scored),
        "values_scored": len(vals),
        "pct_within_tol": round(100 * sum(e <= tol for e in errs) / len(errs), 1) if errs else None,
        "mean_abs_rel_err": round(sum(errs) / len(errs), 4) if errs else None,
        "max_abs_rel_err": round(max(errs), 4) if errs else None,
        "base_points_excluded": sum(r.get("n_base_excluded", 0) for r in results),
        "untilded_excluded": sum(r.get("n_untilded_excluded", 0) for r in results),
        "unparsed": sum(r.get("n_unparsed", 0) for r in results),
        "values_by_series_match": {
            m: sum(1 for v in vals if v["series_match"] == m) for m in ("name", "legend")
        },
        "worst": sorted(vals, key=lambda v: -v["abs_rel_err"])[:5],
        "unmeasured": [
            {"element_id": r["element_id"], "reason": r["reason"] or "no ~ values matched"}
            for r in results
            if r not in scored
        ],
    }


def write_axis_tables(results: list[dict[str, Any]], tol: float, out_dir: Path) -> list[Path]:
    s = summarise(results, tol)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "chart_axis_read.json"
    json_path.write_text(json.dumps({"summary": s, "charts": results}, indent=2), encoding="utf-8")
    csv_path = out_dir / "chart_axis_read_values.csv"
    fields = [
        "element_id",
        "page",
        "period",
        "table_period",
        "series",
        "table_series",
        "series_match",
        "vlm",
        "filing",
        "abs_rel_err",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in results:
            w.writerows(r["values"])
    md = [
        "# VLM axis-read chart values vs the filing's own table",
        "",
        f"Charts the VLM read off the axis (values marked '~'): {s['charts_axis_read']}. "
        f"Scored against the return table printed beside the graph: {s['charts_scored']} charts, "
        f"{s['values_scored']} values (base period excluded: {s['base_points_excluded']} values; "
        f"values without '~': {s['untilded_excluded']}).",
        "",
        f"Within {tol:.0%} relative: {s['pct_within_tol']}%. Mean absolute relative error "
        f"{s['mean_abs_rel_err']}, max {s['max_abs_rel_err']}. Series matched by name: "
        f"{s['values_by_series_match']['name']} values; by the legend printed on the page "
        f"(the crop has none): {s['values_by_series_match']['legend']} values.",
        "",
        "| chart | page | table | values | within tol | mean err | max err | series | notes |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        if r["status"] != "scored" or not r["values"]:
            continue
        e = [v["abs_rel_err"] for v in r["values"]]
        md.append(
            f"| {r['element_id']} | {r['page']} | {r['table_id']} | {len(e)} | "
            f"{sum(x <= tol for x in e)} | {sum(e) / len(e):.4f} | {max(e):.4f} | "
            f"{r['series_matched']}/{r['series_in_chart']} by {r['match']} | "
            f"{'; '.join(r['notes'])} |"
        )
    md += ["", "Worst values:", "", "| chart | page | period | series | VLM | filing | error |"]
    md.append("|---|---|---|---|---|---|---|")
    for v in s["worst"]:
        md.append(
            f"| {v['element_id']} | {v['page']} | {v['period']} | {v['table_series']} | "
            f"{v['vlm']:g} | {v['filing']:g} | {v['abs_rel_err']:.2%} |"
        )
    md += ["", "Unmeasured:", ""]
    md += [f"- {u['element_id']}: {u['reason']}" for u in s["unmeasured"]]
    md_path = out_dir / "chart_axis_read.md"
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    return [md_path, csv_path, json_path]
