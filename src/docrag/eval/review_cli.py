"""Human verification of candidate questions (rich terminal UI).

For each pending candidate the CLI shows the question, proposed answer and metadata, saves a
PNG of the source page with the gold elements outlined, opens it in the default image viewer,
and waits for a decision: [a]ccept, [e]dit, [r]eject, [s]kip, [q]uit.

Progress is written to ``data/eval/review_progress.json`` after every decision, so the review
can be interrupted and resumed. The goldset (``data/eval/goldset.jsonl``) is regenerated from
the progress file on every save: accepted + edited candidates, with ``verified_by`` set.

With a ``target`` (``docrag eval-review --target 150``) the review fills per-category quotas,
the target split by the planned mix (``plan_counts``: 30/37/38/22/15/8 for 150), instead of going
through the candidates in file order (which is grouped by category). Categories are interleaved
at random, seeded (``run.seed``) and weighted by the slots each still needs; within a category
the order is a seeded shuffle. A category at its quota is not offered again, and the review
stops at ``target`` verified questions, never more. An edited question counts for the category
it was edited to. Shortfall rule: a category that runs out of candidates below its quota keeps
what it has, and its unfilled slots go to the categories that still have candidates, in
proportion to their targets; the review says so when it happens. Per-category progress is
printed after every decision.

Every question is shown and written to the goldset with its filing prefix
(``In Alphabet's fiscal 2024 Form 10-K: ...``, see :mod:`docrag.eval.scope`), because retrieval
searches all 60 filings. For an unanswerable candidate the review also shows the filing's PDF
path and the elements of that filing with the most keyword hits, so the reviewer can confirm the
answer is really absent.

``--assist`` (``docrag eval-review --target 150 --assist``) adds the pre-screen
(``data/eval/prescreen.jsonl``, :mod:`docrag.eval.prescreen`): next to each candidate it shows
the recommendation (accept / edit / reject), its reasons and evidence (quote or number and page)
and any proposed edit. The decision is still the reviewer's keypress, typed explicitly: Enter
alone does nothing in assist mode; ``p`` takes the proposed edit as shown, and ``e`` starts the
edit prompts from it. The goldset records the reviewer as ``verified_by`` and does not mark an edit
taken from the pre-screen; the progress file notes what was recommended, for agreement counts.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import subprocess
import sys
from collections import Counter
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw
from rich.markup import escape
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table

from docrag.config import REPO_ROOT, get_settings
from docrag.eval.generate_candidates import TARGET_MIX, plan_counts
from docrag.eval.prescreen import (
    EDITABLE,
    PRESCREEN_FILE,
    PrescreenRecord,
    expected_categories,
    load_prescreen,
    proposed_record,
    summary_lines,
)
from docrag.eval.scope import keyword_hits, pdf_path, scope_question
from docrag.ingest.render import page_image_path
from docrag.schemas import CandidateRecord, GoldRecord
from docrag.utils.logging import get_console
from docrag.utils.paths import resolve_stored_path

console = get_console()

ACTIONS = {"a": "accepted", "e": "edited", "r": "rejected", "s": "skipped", "q": "quit"}
KEYS = "[a]ccept [e]dit [r]eject [s]kip [q]uit"
PROPOSAL_KEY = "p"  # assist mode: take the pre-screen's proposed edit as shown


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
        rec["question"] = scope_question(rec["question"], rec["gold_doc_id"])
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
    tol = f", tol={c.tolerance}" if c.tolerance is not None else ""
    body = (
        f"[bold]{escape(scope_question(c.question, c.gold_doc_id))}[/bold]\n\n"
        f"[green]answer:[/green] {escape(c.answer)}   [dim]({c.answer_type}{tol})[/dim]\n"
        f"[cyan]category:[/cyan] {c.category}   [cyan]difficulty:[/cyan] {c.difficulty}\n"
        f"[cyan]doc:[/cyan] {c.gold_doc_id}  page {c.gold_pages}  "
        f"elements {escape(str(c.gold_elements))}\n"
        f"[dim]notes:[/dim] {escape(c.notes or '-')}\n"
        f"[dim]proposed by:[/dim] {escape(str(c.proposed_by))}   "
        f"[dim]crop:[/dim] {escape(str(crop or '-'))}"
    )
    console.print(Panel(body, title=escape(f"[{idx}/{total}] {c.qid}"), border_style="blue"))
    if c.category == "unanswerable" or c.answer_type == "unanswerable":
        _show_absence_check(c)


def _show_absence_check(c: CandidateRecord) -> None:
    """The filing's PDF and its elements with the most keyword hits, to confirm the answer is
    really not in the filing."""
    kws, hits = keyword_hits(c.question, c.gold_doc_id)
    console.print(f"filing PDF: {pdf_path(c.gold_doc_id)}", markup=False)
    console.print(f"keywords: {', '.join(kws) or '-'}", markup=False)
    if not hits:
        console.print("no element of the filing contains any keyword", markup=False)
    for h in hits:
        console.print(
            f"  p{h['page']} {h['type']} [{len(h['matched'])}/{len(kws)}: "
            f"{', '.join(h['matched'])}] {h['snippet']}",
            markup=False,
        )


def _show_prescreen(rec: PrescreenRecord | None, c: CandidateRecord) -> None:
    """The pre-screen's recommendation, reasons, evidence and proposed edit (assist mode)."""
    if rec is None:
        console.print("pre-screen: none for this candidate", markup=False)
        return
    console.print(f"pre-screen recommends: {rec.recommendation.upper()}", markup=False)
    for r in rec.reasons:
        console.print(f"  reason: {r}", markup=False)
    if rec.flags:
        console.print(f"  flags: {', '.join(rec.flags)}", markup=False)
    if rec.near_duplicates:
        console.print(f"  near-duplicates: {', '.join(rec.near_duplicates)}", markup=False)
    for e in rec.evidence:
        page = f"p{e.page}" if e.page is not None else "filing"
        where = f" ({e.where})" if e.where else ""
        console.print(f"  evidence {page}{where}: {e.quote}", markup=False)
    for k, v in (rec.proposed_edit or {}).items():
        console.print(f"  proposed {k}: {getattr(c, k)!r} -> {v!r}", markup=False)
    if rec.proposed_edit:
        console.print(f"  [{PROPOSAL_KEY}] takes the proposed edit as shown", markup=False)


def _edit(
    c: CandidateRecord, ask: Callable[..., str], start: dict[str, Any] | None = None
) -> dict[str, Any]:
    """The edit prompts, each starting from the candidate's value (or ``start``'s, the
    pre-screen's proposal in assist mode): Enter keeps it."""
    v = {**{k: getattr(c, k) for k in EDITABLE}, **(start or {})}
    rec: dict[str, Any] = {}
    console.print("[dim]the filing prefix is added to the question automatically[/dim]")
    rec["question"] = ask("question", default=v["question"])
    rec["answer"] = ask("answer", default=v["answer"])
    rec["answer_type"] = ask(
        "answer_type",
        default=v["answer_type"],
        choices=["numeric", "string", "boolean", "unanswerable"],
    )
    tol = ask(
        "tolerance (relative, blank for default)",
        default="" if v["tolerance"] is None else str(v["tolerance"]),
    )
    rec["tolerance"] = float(tol) if tol.strip() else None
    rec["category"] = ask("category", default=v["category"], choices=list(TARGET_MIX))
    rec["difficulty"] = ask(
        "difficulty", default=v["difficulty"], choices=["easy", "medium", "hard"]
    )
    pages = ask("gold_pages (comma separated)", default=",".join(map(str, v["gold_pages"])))
    rec["gold_pages"] = [int(x) for x in pages.replace(" ", "").split(",") if x]
    els = ask("gold_elements (comma separated)", default=",".join(v["gold_elements"]))
    rec["gold_elements"] = [x.strip() for x in els.split(",") if x.strip()]
    rec["notes"] = ask("notes", default=v["notes"])
    return rec


def _decision(ask: Callable[..., str], keys: list[str], assist: bool) -> str:
    """The reviewer's key. Assist mode has no default: Enter alone (or any other key) asks
    again, so every decision is typed."""
    if not assist:
        return ask("decision", choices=keys, default="a").strip().lower()
    while True:
        key = ask("decision", choices=keys).strip().lower()
        if key in keys:
            return key
        console.print(f"type one of {', '.join(keys)} (Enter alone does nothing)", markup=False)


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


def _shuffled(cands: list[CandidateRecord], seed: int) -> list[CandidateRecord]:
    """A seeded order that depends only on the seed and each qid (the same in every session)."""
    return sorted(cands, key=lambda c: hashlib.sha256(f"{seed}:{c.qid}".encode()).hexdigest())


def _undecided(c: CandidateRecord, progress: dict[str, dict[str, Any]]) -> bool:
    return progress.get(c.qid, {}).get("status") in (None, "skipped")


def _expected(c: CandidateRecord, expected: dict[str, str] | None) -> str:
    """The category an undecided candidate is drawn for: the pre-screen's proposed category in
    assist mode (``expected``), else its own."""
    return (expected or {}).get(c.qid, str(c.category))


def effective_quotas(
    candidates: list[CandidateRecord],
    progress: dict[str, dict[str, Any]],
    quotas: dict[str, int],
    expected: dict[str, str] | None = None,
) -> tuple[dict[str, int], dict[str, int]]:
    """The quotas after the shortfall rule, and the slots each exhausted category gave up.

    A category with no undecided candidate left below its quota keeps what it has verified;
    its unfilled slots go to the categories that still have undecided candidates, in proportion
    to their targets (largest remainder, ties in the planned order), repeated if a receiving
    category runs out too. The quotas never sum to more than the target."""
    verified = verified_by_category(candidates, progress)
    undecided = Counter(_expected(c, expected) for c in candidates if _undecided(c, progress))
    q = dict(quotas)
    short: dict[str, int] = {}
    order = list(quotas)
    while True:
        out = [k for k in order if k not in short and undecided[k] == 0 and verified[k] < q[k]]
        if not out:
            break
        gap = 0
        for k in out:
            short[k] = q[k] - verified[k]
            gap += short[k]
            q[k] = verified[k]
        takers = [k for k in order if k not in short and undecided[k] > 0]
        if not takers:
            break  # nothing left to review anywhere: the target cannot be met
        weight = sum(quotas[k] for k in takers)
        shares = {k: gap * quotas[k] / weight for k in takers}
        extra = {k: int(shares[k]) for k in takers}
        rest = gap - sum(extra.values())
        for k in sorted(takers, key=lambda k: (-(shares[k] - extra[k]), order.index(k)))[:rest]:
            extra[k] += 1
        for k in takers:
            q[k] += extra[k]
    return q, short


def next_for_quota(
    candidates: list[CandidateRecord],
    progress: dict[str, dict[str, Any]],
    quotas: dict[str, int],
    offered: set[str],
    seed: int = 42,
    expected: dict[str, str] | None = None,
) -> CandidateRecord | None:
    """The next candidate to review under per-category ``quotas`` (None once their sum is
    verified, or nothing is left to offer). The category is drawn at random, weighted by the
    slots it still needs (:func:`effective_quotas`), from a generator seeded by ``seed`` and the
    number of decisions so far, so the order is reproducible and a resumed review continues as
    an uninterrupted one would; within a category, candidates come in a seeded shuffle, never in
    file order. ``offered`` holds candidates already shown in this session, so a skipped one is
    not shown again until the next session. With ``expected`` (assist mode: the pre-screen's
    proposed category per qid) a candidate is drawn for the category it would land in, so one
    the pre-screen moves into a category already at its quota is not offered."""
    verified = verified_by_category(candidates, progress)
    if sum(verified.values()) >= sum(quotas.values()):
        return None
    eff, _ = effective_quotas(candidates, progress, quotas, expected)
    pending: dict[str, list[CandidateRecord]] = {}
    for c in _shuffled(candidates, seed):
        if c.qid not in offered and _undecided(c, progress):
            pending.setdefault(_expected(c, expected), []).append(c)
    order = list(quotas)
    open_ = [k for k in order if pending.get(k) and verified[k] < eff.get(k, 0)]
    if not open_:
        return None
    decided = sum(1 for c in candidates if not _undecided(c, progress))
    rng = random.Random(f"{seed}:{decided}")
    cat = rng.choices(open_, weights=[eff[k] - verified[k] for k in open_])[0]
    return pending[cat][0]


def quota_line(
    candidates: list[CandidateRecord],
    progress: dict[str, dict[str, Any]],
    quotas: dict[str, int],
    expected: dict[str, str] | None = None,
) -> str:
    v = verified_by_category(candidates, progress)
    eff, _ = effective_quotas(candidates, progress, quotas, expected)
    parts = ", ".join(f"{cat} {v[cat]}/{eff[cat]}" for cat in quotas)
    return f"verified {sum(v.values())}/{sum(quotas.values())}: {parts}"


def shortfall_notice(
    candidates: list[CandidateRecord],
    progress: dict[str, dict[str, Any]],
    quotas: dict[str, int],
    expected: dict[str, str] | None = None,
) -> str | None:
    """What the shortfall rule changed, or None while every category has candidates left."""
    eff, short = effective_quotas(candidates, progress, quotas, expected)
    if not short:
        return None
    gone = ", ".join(f"{k} ran out at {eff[k]}/{quotas[k]}" for k in short)
    moved = ", ".join(f"{k} +{eff[k] - quotas[k]}" for k in quotas if eff[k] > quotas[k])
    n = sum(short.values())
    return (
        f"shortfall: {gone}; {'its' if len(short) == 1 else 'their'} {n} unfilled slot(s) go to "
        f"{moved or 'no category (none has candidates left)'}, in proportion to the targets"
    )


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
    seed: int = 42,
    assist: bool = False,
    prescreen_path: Path | None = None,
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
    recs: dict[str, PrescreenRecord] = {}
    if assist:
        prescreen_path = prescreen_path or settings.eval_dir / PRESCREEN_FILE
        recs = load_prescreen(prescreen_path)
        if not recs:
            raise FileNotFoundError(f"--assist needs the pre-screen file {prescreen_path}")
        console.print(
            f"assist mode: pre-screen of {len(recs)} candidates ({prescreen_path}); type every "
            "decision (Enter alone does nothing)",
            markup=False,
        )
        for line in summary_lines(candidates, recs):
            console.print(f"  pre-screen {line}", markup=False)
    expected = expected_categories(recs) if assist else None
    console.print(
        f"{len(candidates)} candidates, {len(pending)} pending. Keys: {KEYS}"
        + (f" [{PROPOSAL_KEY}] proposed edit" if assist else ""),
        markup=False,
    )

    def queue() -> Iterator[CandidateRecord]:
        if quotas is None:
            yield from pending
            return
        offered: set[str] = set()
        while (
            c := next_for_quota(candidates, progress, quotas, offered, seed, expected)
        ) is not None:
            offered.add(c.qid)
            yield c  # its decision is in ``progress`` before the next one is picked

    notice: str | None = None
    if quotas is not None:
        console.print(
            f"quotas for {target} verified questions (seed {seed}): "
            + quota_line(candidates, progress, quotas, expected)
        )
        notice = shortfall_notice(candidates, progress, quotas, expected)
        if notice:
            console.print(f"[yellow]{notice}[/yellow]", markup=True)
    for idx, c in enumerate(queue(), start=1):
        crop = render_review_crop(c, crops_dir, dpi)
        if quotas is None:
            _show(c, idx, len(pending), crop)
        else:
            _show(
                c, sum(verified_by_category(candidates, progress).values()) + 1, target or 0, crop
            )
        rec = recs.get(c.qid)
        if assist:
            _show_prescreen(rec, c)
        if crop is not None:
            opener(crop)
        keys = list(ACTIONS) + ([PROPOSAL_KEY] if assist and rec and rec.proposed_edit else [])
        key = _decision(ask, keys, assist)
        status = "edited" if key == PROPOSAL_KEY else ACTIONS.get(key, "skipped")
        if status == "quit":
            break
        entry: dict[str, Any] = {"status": status, "verified_by": reviewer}
        if key == PROPOSAL_KEY and rec is not None:
            entry["record"] = {**proposed_record(c, rec), "verified_by": reviewer}
        elif status == "edited":
            start = proposed_record(c, rec) if rec is not None and rec.proposed_edit else None
            entry["record"] = _edit(c, ask, start)
            entry["record"]["verified_by"] = reviewer
        elif status == "accepted":
            entry["record"] = {"verified_by": reviewer}
        if assist:  # what was recommended (agreement counts); never copied into the goldset
            entry["prescreen"] = rec.recommendation if rec else None
            entry["took_proposal"] = key == PROPOSAL_KEY
        progress[c.qid] = entry
        save_progress(progress_path, progress)
        n = write_goldset(goldset_path, candidates, progress)
        console.print(f"[dim]saved: {status}; goldset now has {n} records[/dim]")
        if quotas is not None:
            console.print(quota_line(candidates, progress, quotas, expected), markup=False)
            now = shortfall_notice(candidates, progress, quotas, expected)
            if now and now != notice:
                console.print(f"[yellow]{now}[/yellow]", markup=True)
            notice = now
    if quotas is not None:
        done = sum(verified_by_category(candidates, progress).values()) >= sum(quotas.values())
        console.print(
            ("target reached: " if done else "stopped before the target: ")
            + quota_line(candidates, progress, quotas, expected)
        )
    summarize(candidates, progress)
    n = write_goldset(goldset_path, candidates, progress)
    console.print(f"goldset: {n} verified records -> {goldset_path}")
    return progress
