"""Human verification of candidate questions (rich terminal UI).

For each pending candidate the CLI shows the question, proposed answer and metadata, saves a
PNG of the source page with the gold elements outlined, opens it in the default image viewer,
and waits for a decision: [a]ccept, [e]dit, [r]eject, [s]kip, [q]uit.

Progress is written to ``data/eval/review_progress.json`` after every decision, so the review
can be interrupted and resumed. The goldset (``data/eval/goldset.jsonl``) is regenerated from
the progress file on every save: accepted + edited candidates, with ``verified_by`` set.

With a ``target`` (``docrag eval-review --target 150``) the review fills per-category quotas,
the target split by the planned mix (``plan_counts``), instead of going through the candidates
in file order (which is grouped by category): the next candidate always comes from the category
furthest below its quota, a category at its quota is not offered again, and the review stops at
``target`` verified questions. An edited question counts for the category it was edited to. If
a category runs out of candidates below its quota, the others fill the gap.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections import Counter
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table

from docrag.config import REPO_ROOT, get_settings
from docrag.eval.generate_candidates import TARGET_MIX, plan_counts
from docrag.ingest.render import page_image_path
from docrag.schemas import CandidateRecord, GoldRecord
from docrag.utils.logging import get_console
from docrag.utils.paths import resolve_stored_path

console = get_console()

ACTIONS = {"a": "accepted", "e": "edited", "r": "rejected", "s": "skipped", "q": "quit"}


def load_candidates(path: Path) -> list[CandidateRecord]:
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(CandidateRecord.model_validate_json(line))
    return out


def load_progress(path: Path) -> dict[str, dict[str, Any]]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def save_progress(path: Path, progress: dict[str, dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(progress, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def write_goldset(
    goldset_path: Path, candidates: list[CandidateRecord], progress: dict[str, dict[str, Any]]
) -> int:
    rows: list[GoldRecord] = []
    for c in candidates:
        p = progress.get(c.qid)
        if not p or p["status"] not in ("accepted", "edited"):
            continue
        rec = c.model_dump()
        rec.update(p.get("record", {}))
        gold = GoldRecord(**{k: rec[k] for k in GoldRecord.model_fields})
        rows.append(gold)
    goldset_path.parent.mkdir(parents=True, exist_ok=True)
    with open(goldset_path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(r.model_dump_json() + "\n")
    return len(rows)


# ---------------------------------------------------------------------------------------
# Crop rendering
# ---------------------------------------------------------------------------------------


def _find_elements(c: CandidateRecord) -> list[dict[str, Any]]:
    """Look up gold element bboxes from any parsed directory that holds the document."""
    settings = get_settings()
    for base in (settings.processed_dir / "parsed", settings.processed_dir / "layout"):
        if not base.exists():
            continue
        for d in sorted(base.iterdir()):
            p = d / f"{c.gold_doc_id}.json"
            if p.exists():
                data = json.loads(p.read_text(encoding="utf-8"))
                return [e for e in data["elements"] if e["element_id"] in set(c.gold_elements)]
    return []


def render_review_crop(c: CandidateRecord, out_dir: Path, dpi: int) -> Path | None:
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{c.qid}.png"
    if out.exists():
        return out
    page = c.gold_pages[0] if c.gold_pages else None
    src: Path | None = None
    if page:
        src = page_image_path(c.gold_doc_id, page, dpi)
    if (src is None or not src.exists()) and c.crop_path:
        src = resolve_stored_path(c.crop_path)
    if src is None or not src.exists():
        return None
    img = Image.open(src).convert("RGB")
    draw = ImageDraw.Draw(img)
    w, h = img.size
    for e in _find_elements(c):
        b = e["bbox"]
        draw.rectangle(
            [b["l"] * w, b["t"] * h, b["r"] * w, b["b"] * h], outline=(226, 73, 72), width=6
        )
    if max(w, h) > 1800:
        s = 1800 / max(w, h)
        img = img.resize((int(w * s), int(h * s)))
    img.save(out)
    return out


def open_image(path: Path) -> None:
    try:
        if sys.platform == "win32":
            os.startfile(str(path))
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(path)])
        else:
            subprocess.Popen(["xdg-open", str(path)])
    except OSError as e:
        console.print(f"[yellow]could not open image viewer: {e}[/yellow]")


# ---------------------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------------------


def _show(c: CandidateRecord, idx: int, total: int, crop: Path | None) -> None:
    body = (
        f"[bold]{c.question}[/bold]\n\n"
        f"[green]answer:[/green] {c.answer}   [dim]({c.answer_type}"
        f"{', tol=' + str(c.tolerance) if c.tolerance is not None else ''})[/dim]\n"
        f"[cyan]category:[/cyan] {c.category}   [cyan]difficulty:[/cyan] {c.difficulty}\n"
        f"[cyan]doc:[/cyan] {c.gold_doc_id}  page {c.gold_pages}  elements {c.gold_elements}\n"
        f"[dim]notes:[/dim] {c.notes or '-'}\n"
        f"[dim]proposed by:[/dim] {c.proposed_by}   [dim]crop:[/dim] {crop or '-'}"
    )
    console.print(Panel(body, title=f"[{idx}/{total}] {c.qid}", border_style="blue"))


def _edit(c: CandidateRecord, ask: Callable[..., str]) -> dict[str, Any]:
    rec: dict[str, Any] = {}
    rec["question"] = ask("question", default=c.question)
    rec["answer"] = ask("answer", default=c.answer)
    rec["answer_type"] = ask(
        "answer_type",
        default=c.answer_type,
        choices=["numeric", "string", "boolean", "unanswerable"],
    )
    tol = ask(
        "tolerance (relative, blank for default)",
        default="" if c.tolerance is None else str(c.tolerance),
    )
    rec["tolerance"] = float(tol) if tol.strip() else None
    rec["category"] = ask("category", default=c.category, choices=list(TARGET_MIX))
    rec["difficulty"] = ask("difficulty", default=c.difficulty, choices=["easy", "medium", "hard"])
    pages = ask("gold_pages (comma separated)", default=",".join(map(str, c.gold_pages)))
    rec["gold_pages"] = [int(x) for x in pages.replace(" ", "").split(",") if x]
    els = ask("gold_elements (comma separated)", default=",".join(c.gold_elements))
    rec["gold_elements"] = [x.strip() for x in els.split(",") if x.strip()]
    rec["notes"] = ask("notes", default=c.notes)
    return rec


def _category(c: CandidateRecord, progress: dict[str, dict[str, Any]]) -> str:
    """The candidate's category after review (an edit can change it)."""
    return str(progress.get(c.qid, {}).get("record", {}).get("category") or c.category)


def verified_by_category(
    candidates: list[CandidateRecord], progress: dict[str, dict[str, Any]]
) -> Counter[str]:
    return Counter(
        _category(c, progress)
        for c in candidates
        if progress.get(c.qid, {}).get("status") in ("accepted", "edited")
    )


def next_for_quota(
    candidates: list[CandidateRecord],
    progress: dict[str, dict[str, Any]],
    quotas: dict[str, int],
    offered: set[str],
) -> CandidateRecord | None:
    """The next candidate to review under per-category ``quotas`` (None once their sum is
    verified, or nothing is left): the first undecided one, in file order, of the category
    furthest below its quota as a share of it. ``offered`` holds candidates already shown in
    this session, so a skipped one is not shown again until the next session."""
    verified = verified_by_category(candidates, progress)
    if sum(verified.values()) >= sum(quotas.values()):
        return None
    pending: dict[str, list[CandidateRecord]] = {}
    for c in candidates:
        if c.qid not in offered and progress.get(c.qid, {}).get("status") in (None, "skipped"):
            pending.setdefault(c.category, []).append(c)
    if not pending:
        return None
    below = [cat for cat in pending if verified[cat] < quotas.get(cat, 0)]
    order = list(TARGET_MIX)

    def need(cat: str) -> tuple[float, int]:
        q = quotas.get(cat, 0)
        share = (q - verified[cat]) / q if q else -float(verified[cat])
        return (share, -(order.index(cat) if cat in order else len(order)))

    # every category below its quota is out of candidates: the others fill the gap
    cat = max(below or list(pending), key=need)
    return pending[cat][0]


def quota_line(
    candidates: list[CandidateRecord], progress: dict[str, dict[str, Any]], quotas: dict[str, int]
) -> str:
    v = verified_by_category(candidates, progress)
    parts = ", ".join(f"{cat} {v[cat]}/{q}" for cat, q in quotas.items())
    return f"verified {sum(v.values())}/{sum(quotas.values())}: {parts}"


def summarize(candidates: list[CandidateRecord], progress: dict[str, dict[str, Any]]) -> None:
    t = Table(title="Review progress")
    t.add_column("category")
    t.add_column("target %")
    t.add_column("accepted")
    t.add_column("edited")
    t.add_column("rejected")
    t.add_column("pending")
    by_cat: dict[str, Counter[str]] = {}
    for c in candidates:
        st = progress.get(c.qid, {}).get("status", "pending")
        by_cat.setdefault(c.category, Counter())[st] += 1
    for cat in TARGET_MIX:
        cc = by_cat.get(cat, Counter())
        t.add_row(
            cat,
            f"{TARGET_MIX[cat]:.0%}",
            str(cc["accepted"]),
            str(cc["edited"]),
            str(cc["rejected"]),
            str(cc["pending"] + cc["skipped"]),
        )
    console.print(t)


def run_review(
    candidates_path: Path,
    goldset_path: Path,
    reviewer: str = "human",
    ask: Callable[..., str] | None = None,
    opener: Callable[[Path], None] | None = None,
    dpi: int | None = None,
    target: int | None = None,
) -> dict[str, dict[str, Any]]:
    settings = get_settings()
    candidates_path = (
        candidates_path if candidates_path.is_absolute() else REPO_ROOT / candidates_path
    )
    goldset_path = goldset_path if goldset_path.is_absolute() else REPO_ROOT / goldset_path
    progress_path = settings.eval_dir / "review_progress.json"
    crops_dir = settings.eval_dir / "crops"
    dpi = dpi or 200
    ask = ask or (lambda prompt, **kw: Prompt.ask(prompt, **kw))
    opener = opener or open_image
    candidates = load_candidates(candidates_path)
    progress = load_progress(progress_path)
    pending = [c for c in candidates if progress.get(c.qid, {}).get("status") in (None, "skipped")]
    quotas = plan_counts(target) if target else None
    console.print(
        f"{len(candidates)} candidates, {len(pending)} pending. Keys: [a]ccept [e]dit [r]eject [s]kip [q]uit"
    )

    def queue() -> Iterator[CandidateRecord]:
        if quotas is None:
            yield from pending
            return
        offered: set[str] = set()
        while (c := next_for_quota(candidates, progress, quotas, offered)) is not None:
            offered.add(c.qid)
            yield c  # its decision is in ``progress`` before the next one is picked

    if quotas is not None:
        console.print(
            f"quotas for {target} verified questions: {quota_line(candidates, progress, quotas)}"
        )
    for idx, c in enumerate(queue(), start=1):
        crop = render_review_crop(c, crops_dir, dpi)
        if quotas is None:
            _show(c, idx, len(pending), crop)
        else:
            _show(
                c, sum(verified_by_category(candidates, progress).values()) + 1, target or 0, crop
            )
        if crop is not None:
            opener(crop)
        key = ask("decision", choices=list(ACTIONS), default="a").strip().lower()
        status = ACTIONS.get(key, "skipped")
        if status == "quit":
            break
        entry: dict[str, Any] = {"status": status, "verified_by": reviewer}
        if status == "edited":
            entry["record"] = _edit(c, ask)
            entry["record"]["verified_by"] = reviewer
        elif status == "accepted":
            entry["record"] = {"verified_by": reviewer}
        progress[c.qid] = entry
        save_progress(progress_path, progress)
        n = write_goldset(goldset_path, candidates, progress)
        console.print(f"[dim]saved: {status}; goldset now has {n} records[/dim]")
        if quotas is not None:
            console.print(f"[dim]{quota_line(candidates, progress, quotas)}[/dim]")
    if quotas is not None:
        done = sum(verified_by_category(candidates, progress).values()) >= sum(quotas.values())
        console.print(
            ("target reached: " if done else "stopped before the target: ")
            + quota_line(candidates, progress, quotas)
        )
    summarize(candidates, progress)
    n = write_goldset(goldset_path, candidates, progress)
    console.print(f"goldset: {n} verified records -> {goldset_path}")
    return progress
