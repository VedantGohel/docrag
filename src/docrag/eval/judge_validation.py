"""Judge validation (docs/METHODOLOGY.md section 6, PROGRESS.md D64).

The author labels a frozen sample of judged answers drawn from every official run; the raw
agreement (with a Wilson 95% interval) and Cohen's kappa compare those labels with the LLM
judge's verdicts. Four stages, kept apart so that neither the pre-screen nor the author sees a
verdict before the author's label is stored:

1. ``docrag judge-validate --draw``, once, after the last run of the sweep is in the results
   database: the judged string answers of every run are pooled (a no-answer is never judged, so
   never pooled); answers with the same question id and the same normalized prediction are one
   item; 50 items are drawn with seed 42, at most 3 credited to any run. Each item records the
   run it was drawn for and every run that gave it, and carries no verdict. ``sample.jsonl`` is
   written once and made read-only; its SHA-256 goes into ``sample.manifest.json``, and a second
   draw is refused.
2. The pre-screen, ``prescreen.jsonl``: one suggested label per item, with reasons and evidence,
   made from the frozen sample (each record names the sample's SHA-256), never from a verdict.
3. ``docrag judge-validate --assist``: shows the question, the gold answer, the prediction, the
   evidence and the suggestion, nothing else (no verdict, no run). The author types every label
   (Enter alone does nothing); ``labels.json`` holds only the author's labels.
4. ``docrag judge-validate --score`` (run by itself once every item is labeled): only now are the
   verdicts read from the results database and joined to the labels and the suggestions.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import stat
import unicodedata
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import Field
from rich.markup import escape
from rich.panel import Panel
from rich.prompt import Prompt

from docrag.config import StrictModel, get_settings
from docrag.eval import results_db
from docrag.eval.metrics import cohens_kappa
from docrag.eval.prescreen import Evidence
from docrag.utils.logging import get_console

console = get_console()

SAMPLE_FILE = "sample.jsonl"
MANIFEST_FILE = "sample.manifest.json"
PRESCREEN_FILE = "prescreen.jsonl"
LABELS_FILE = "labels.json"
SAMPLE_N = 50
SEED = 42
PER_RUN_CAP = 3
# A run family's agreement and its interval are reported from this many labeled items; a smaller
# family gets its counts only (with at most 3 items per run, the vision arms can have 9 and
# generator_alt 3).
MIN_FAMILY_N = 10
FAMILIES = ("text pipelines", "vision arms", "generator_alt")
VISION_PIPELINES = ("B", "C")  # the pipelines that retrieve pages with a page index
NORMALIZATION = "Unicode NFKC, whitespace runs collapsed to one space, ends stripped, casefolded"
LABEL_KEYS = ["y", "n", "s", "q"]  # correct, incorrect, skip for now, quit
WILSON_Z = 1.959963984540054  # two-sided 95%


class JudgeValidationError(RuntimeError):
    """The sample, the pre-screen or the labels are not what the stage needs."""


class Producer(StrictModel):
    run_name: str
    run_hash: str


class SampleItem(StrictModel):
    """One distinct judged answer of the frozen sample. It never holds a verdict."""

    item: str  # "<qid>:<first 12 hex of the SHA-256 of the normalized prediction>"
    qid: str
    question: str | None = None
    gold: str
    predicted: str  # exactly as the run it was drawn for gave it
    category: str
    answer_type: str
    run_name: str  # the run the item was drawn for (its family is reported)
    run_hash: str
    family: str
    runs: list[Producer]  # every run that gave this answer


class JudgePrescreenRecord(StrictModel):
    """A suggested label for one sampled item, made from the frozen sample, never a verdict."""

    item: str
    sample_sha256: str  # the frozen sample the suggestion was made from
    suggestion: Literal["correct", "incorrect"]
    reasons: list[str] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)
    by: str = "prescreen"
    at: str = ""


def validation_dir() -> Path:
    return get_settings().data_dir / "judge_validation"


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def normalize_prediction(predicted: Any) -> str:
    text = unicodedata.normalize("NFKC", "" if predicted is None else str(predicted))
    return " ".join(text.split()).casefold()


def item_key(qid: str, predicted: Any) -> str:
    """One distinct judged answer: the question id and the normalized prediction."""
    digest = _sha256(normalize_prediction(predicted).encode("utf-8"))[:12]
    return f"{qid}:{digest}"


def run_family(run: Mapping[str, Any]) -> str:
    """``vision arms`` (pipelines B and C, with either page embedder), ``generator_alt``, or
    ``text pipelines`` (every other run, base and naive_baseline included)."""
    cfg = run.get("config") or {}
    if cfg.get("pipeline") in VISION_PIPELINES:
        return "vision arms"
    if run.get("run_name") == "generator_alt":
        return "generator_alt"
    return "text pipelines"


def sweep_runs(base: Path) -> dict[str, str]:
    """``{run name: run ID}`` of every run of the sweep: base and each ablation file."""
    from docrag.config import load_config
    from docrag.eval.runner import list_ablation_files

    out = {"base": load_config(base, inline={"run.arm_kind": "base"}).run_hash()}
    for f in list_ablation_files():
        cfg = load_config(base, [f], {})
        out[cfg.run.name] = cfg.run_hash()
    return out


# ---------------------------------------------------------------------------------------
# 1. Draw and freeze
# ---------------------------------------------------------------------------------------


def pool_answers(
    runs: Sequence[Mapping[str, Any]], db_path: Path | None = None
) -> tuple[dict[str, list[tuple[Mapping[str, Any], Mapping[str, Any]]]], Counter[str]]:
    """Distinct judged answers -> ``[(run, row)]`` of every run that gave one, and the counts of
    judged answers, no-answers (left out) and other unjudged answers (left out)."""
    pool: dict[str, list[tuple[Mapping[str, Any], Mapping[str, Any]]]] = {}
    counts: Counter[str] = Counter()
    for run in runs:
        for row in results_db.fetch_question_results(run["run_hash"], db_path):
            if row.get("no_answer"):
                counts["no_answers_left_out"] += 1
            elif row.get("judge_score") is None:
                counts["not_judged"] += 1
            else:
                counts["judged_answers"] += 1
                pool.setdefault(item_key(row["qid"], row["predicted"]), []).append((run, row))
    counts["distinct_items"] = len(pool)
    return pool, counts


def sweep_in_db(
    expected_runs: Mapping[str, str], db_path: Path | None = None
) -> list[dict[str, Any]]:
    """The sweep's runs in the results database, by name; refused unless it holds exactly them."""
    runs = sorted(
        (r for r in results_db.fetch_runs(db_path) if not r.get("stub")),
        key=lambda r: r["run_name"],
    )
    have = {r["run_name"]: r["run_hash"] for r in runs}
    if have != dict(expected_runs):
        missing = sorted(set(expected_runs) - set(have))
        extra = sorted(set(have) - set(expected_runs))
        changed = sorted(k for k in set(have) & set(expected_runs) if have[k] != expected_runs[k])
        raise JudgeValidationError(
            "the sample is drawn only when the results database holds every run of the sweep: "
            f"{len(have)} runs there, {len(expected_runs)} expected; missing {missing}, "
            f"unexpected {extra}, different run ID {changed}"
        )
    return runs


def draw_sample(
    expected_runs: Mapping[str, str],
    questions: Mapping[str, str],
    n: int = SAMPLE_N,
    seed: int = SEED,
    per_run_cap: int = PER_RUN_CAP,
    db_path: Path | None = None,
) -> tuple[list[SampleItem], dict[str, Any]]:
    """Draw ``n`` distinct judged answers: shuffle the items (sorted keys, seeded), credit each to
    one of the runs that gave it and still has room (the same seeded generator chooses), skip it
    when none has. Refused unless the database holds exactly the sweep's runs."""
    runs = sweep_in_db(expected_runs, db_path)
    pool, counts = pool_answers(runs, db_path)
    rng = random.Random(seed)
    keys = sorted(pool)
    rng.shuffle(keys)
    per_run: Counter[str] = Counter()
    taken: list[SampleItem] = []
    for k in keys:
        room = [(run, row) for run, row in pool[k] if per_run[run["run_name"]] < per_run_cap]
        if not room:
            continue
        run, row = room[rng.randrange(len(room))]
        per_run[run["run_name"]] += 1
        taken.append(
            SampleItem(
                item=k,
                qid=row["qid"],
                question=questions.get(row["qid"]),
                gold=str(row["gold"]),
                predicted=str(row["predicted"]),
                category=str(row["category"]),
                answer_type=str(row["answer_type"]),
                run_name=run["run_name"],
                run_hash=run["run_hash"],
                family=run_family(run),
                runs=[Producer(run_name=p["run_name"], run_hash=p["run_hash"]) for p, _ in pool[k]],
            )
        )
        if len(taken) == n:
            break
    if len(taken) < n:
        raise JudgeValidationError(
            f"only {len(taken)} of {n} items could be drawn ({counts['distinct_items']} distinct "
            f"judged answers, at most {per_run_cap} per run)"
        )
    taken.sort(key=lambda it: it.item)
    info = {
        "pool": dict(sorted(counts.items())),
        "credited_per_run": dict(sorted(per_run.items())),
        "families": dict(sorted(Counter(it.family for it in taken).items())),
        "items_given_by_several_runs": sum(len(it.runs) > 1 for it in taken),
    }
    return taken, info


def freeze_sample(
    items: Sequence[SampleItem],
    info: Mapping[str, Any],
    runs: Mapping[str, str],
    out_dir: Path | None = None,
    seed: int = SEED,
    per_run_cap: int = PER_RUN_CAP,
    db_path: Path | None = None,
) -> Path:
    """Write the sample once, read-only, and its SHA-256 into the manifest."""
    out_dir = out_dir or validation_dir()
    sample_path, manifest_path = out_dir / SAMPLE_FILE, out_dir / MANIFEST_FILE
    if sample_path.exists() or manifest_path.exists():
        raise JudgeValidationError(
            f"{sample_path} is already drawn and frozen; the sample is never drawn again"
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    data = "".join(it.model_dump_json() + "\n" for it in items).encode("utf-8")
    sample_path.write_bytes(data)
    os.chmod(sample_path, stat.S_IREAD | stat.S_IRGRP | stat.S_IROTH)
    db_path = db_path or get_settings().runs_db
    manifest = {
        "sample_file": SAMPLE_FILE,
        "sha256": _sha256(data),
        "n": len(items),
        "seed": seed,
        "per_run_cap": per_run_cap,
        "normalization": NORMALIZATION,
        "drawn_at": _now(),
        "results_db": {"file": db_path.name, "sha256": _sha256(db_path.read_bytes())},
        "runs": dict(sorted(runs.items())),
        **info,
    }
    manifest_path.write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    return sample_path


def load_sample(out_dir: Path | None = None) -> tuple[list[SampleItem], dict[str, Any]]:
    """The frozen sample, checked against the SHA-256 in its manifest."""
    out_dir = out_dir or validation_dir()
    sample_path, manifest_path = out_dir / SAMPLE_FILE, out_dir / MANIFEST_FILE
    if not (sample_path.exists() and manifest_path.exists()):
        raise JudgeValidationError(
            f"no frozen sample in {out_dir}: draw it first (docrag judge-validate --draw)"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    data = sample_path.read_bytes()
    if _sha256(data) != manifest["sha256"]:
        raise JudgeValidationError(
            f"{sample_path} changed after it was frozen: its SHA-256 is not the manifest's"
        )
    items = [
        SampleItem.model_validate_json(line) for line in data.decode("utf-8").splitlines() if line
    ]
    return items, manifest


# ---------------------------------------------------------------------------------------
# 2-3. Pre-screen and labels
# ---------------------------------------------------------------------------------------


def load_prescreen(
    path: Path, items: Iterable[SampleItem], sample_sha256: str
) -> dict[str, JudgePrescreenRecord]:
    """One suggestion per sampled item, each made from this frozen sample."""
    if not path.exists():
        raise JudgeValidationError(f"--assist needs the pre-screen file {path}")
    out: dict[str, JudgePrescreenRecord] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = JudgePrescreenRecord.model_validate_json(line)
        if rec.item in out:
            raise JudgeValidationError(f"the pre-screen has two suggestions for {rec.item}")
        if rec.sample_sha256 != sample_sha256:
            raise JudgeValidationError(
                f"the pre-screen's suggestion for {rec.item} names sample "
                f"{rec.sample_sha256[:12]}, not the frozen sample {sample_sha256[:12]}"
            )
        out[rec.item] = rec
    want = {it.item for it in items}
    if missing := sorted(want - set(out)):
        raise JudgeValidationError(
            f"the pre-screen has no suggestion for {len(missing)} items: {missing[:5]}"
        )
    if extra := sorted(set(out) - want):
        raise JudgeValidationError(
            f"the pre-screen has {len(extra)} items not in the sample: {extra[:5]}"
        )
    return out


def load_labels(path: Path) -> dict[str, dict[str, Any]]:
    if path.exists():
        data: dict[str, dict[str, Any]] = json.loads(path.read_text(encoding="utf-8"))
        return data
    return {}


def save_labels(path: Path, labels: Mapping[str, Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(labels, indent=1, sort_keys=True) + "\n", encoding="utf-8")


def _ask_label(ask: Callable[..., str]) -> str:
    """The author's key. There is no default: Enter alone (or any other key) asks again."""
    while True:
        key = str(ask("is the prediction correct?", choices=LABEL_KEYS)).strip().lower()
        if key in LABEL_KEYS:
            return key
        console.print("type y, n, s or q (Enter alone does nothing)", markup=False)


def panel_body(it: SampleItem, rec: JudgePrescreenRecord | None) -> str:
    """What the author sees: the question, the gold answer, the prediction and, with --assist,
    the suggestion with its reasons and evidence. Never a verdict, never the run."""
    body = (
        (f"[magenta]question:[/magenta] {escape(it.question)}\n" if it.question else "")
        + f"[cyan]gold:[/cyan] {escape(it.gold)}\n"
        + f"[green]predicted:[/green] {escape(it.predicted)}"
    )
    if rec is not None:
        body += f"\n\n[yellow]pre-screen suggests:[/yellow] {rec.suggestion}"
        for reason in rec.reasons:
            body += f"\n  - {escape(reason)}"
        for ev in rec.evidence:
            where = f" ({escape(ev.where)})" if ev.where else ""
            page = f"p{ev.page}: " if ev.page is not None else ""
            body += f"\n  evidence {page}{escape(ev.quote)}{where}"
    return body


def run_labeling(
    out_dir: Path | None = None,
    labeler: str = "human",
    ask: Callable[..., str] | None = None,
    assist: bool = False,
    prescreen_path: Path | None = None,
    labels_path: Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Label the frozen sample's pending items; resumable. Stores only the author's labels."""
    out_dir = out_dir or validation_dir()
    items, manifest = load_sample(out_dir)
    recs = (
        load_prescreen(prescreen_path or out_dir / PRESCREEN_FILE, items, manifest["sha256"])
        if assist
        else {}
    )
    labels_path = labels_path or out_dir / LABELS_FILE
    labels = load_labels(labels_path)
    if unknown := sorted(set(labels) - {it.item for it in items}):
        raise JudgeValidationError(
            f"{labels_path} has labels for items not in the sample: {unknown[:5]}"
        )
    ask = ask or (lambda prompt, **kw: Prompt.ask(prompt, **kw))
    pending = [it for it in items if it.item not in labels]
    console.print(
        f"{len(items)} sampled answers, {len(pending)} to label. Type y (correct), n (incorrect), "
        "s (skip for now) or q (quit); Enter alone does nothing."
        + (" The suggestion is the pre-screen's; the label is yours." if assist else ""),
        markup=False,
    )
    for i, it in enumerate(pending, start=1):
        console.print(
            Panel(
                panel_body(it, recs.get(it.item)),
                title=escape(f"[{i}/{len(pending)}] {it.item}"),
                border_style="blue",
            )
        )
        typed = _ask_label(ask)
        if typed == "q":
            break
        if typed == "s":
            continue
        labels[it.item] = {"human_correct": typed == "y", "labeler": labeler, "at": _now()}
        save_labels(labels_path, labels)
    console.print(f"{sum(it.item in labels for it in items)}/{len(items)} labeled", markup=False)
    return labels


# ---------------------------------------------------------------------------------------
# 4. Score: the verdicts are read only here
# ---------------------------------------------------------------------------------------


def join_verdicts(
    items: Sequence[SampleItem],
    labels: Mapping[str, Mapping[str, Any]],
    recs: Mapping[str, JudgePrescreenRecord],
    db_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Each labeled item with the verdict the judge gave the run it was drawn for."""
    by_run: dict[str, dict[str, Mapping[str, Any]]] = {}

    def row(run_hash: str, qid: str) -> Mapping[str, Any] | None:
        if run_hash not in by_run:
            by_run[run_hash] = {
                r["qid"]: r for r in results_db.fetch_question_results(run_hash, db_path)
            }
        return by_run[run_hash].get(qid)

    out = []
    for it in items:
        lab = labels.get(it.item)
        if lab is None:
            continue
        mine = row(it.run_hash, it.qid)
        if (
            mine is None
            or mine.get("judge_score") is None
            or item_key(it.qid, mine["predicted"]) != it.item
        ):
            raise JudgeValidationError(
                f"{it.item}: the results database does not hold the judged answer it was "
                f"drawn from (run {it.run_name})"
            )
        verdicts = {
            bool(r["judge_score"])
            for p in it.runs
            if (r := row(p.run_hash, it.qid)) is not None and r.get("judge_score") is not None
        }
        rec = recs.get(it.item)
        out.append(
            {
                "item": it.item,
                "qid": it.qid,
                "run_name": it.run_name,
                "run_hash": it.run_hash,
                "family": it.family,
                "human_correct": bool(lab["human_correct"]),
                "judge_correct": bool(mine["judge_score"]),
                "labeler": lab.get("labeler", ""),
                "suggested": rec.suggestion if rec else None,
                "n_runs": len(it.runs),
                "verdicts_agree": len(verdicts) == 1,
                "gold": mine.get("gold"),  # for the list of disagreements
                "predicted": mine["predicted"],
            }
        )
    return out


def wilson_interval(k: int, n: int, z: float = WILSON_Z) -> tuple[float, float] | None:
    """Wilson score interval of a proportion ``k / n``."""
    if n == 0:
        return None
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def _r(x: float | None) -> float | None:
    return None if x is None else round(x, 3)


def compute_agreement(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Author (``human_correct``) vs judge (``judge_correct``) over ``rows``."""
    n = len(rows)
    tp = sum(1 for r in rows if r["human_correct"] and r["judge_correct"])
    fp = sum(1 for r in rows if not r["human_correct"] and r["judge_correct"])
    fn = sum(1 for r in rows if r["human_correct"] and not r["judge_correct"])
    tn = n - tp - fp - fn
    ci = wilson_interval(tp + tn, n)
    out: dict[str, Any] = {
        "n": n,
        "agree": tp + tn,
        "agreement": _r((tp + tn) / n) if n else None,
        "agreement_ci95": [_r(ci[0]), _r(ci[1])] if ci else None,
        "kappa": None,
        "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "labels": {
            "author": {"correct": tp + fn, "incorrect": fp + tn},
            "judge": {"correct": tp + fp, "incorrect": fn + tn},
        },
        "judge_precision": _r(tp / (tp + fp)) if tp + fp else None,
        "judge_recall": _r(tp / (tp + fn)) if tp + fn else None,
    }
    if n < 2:
        out["verdict"] = "not enough labels (need at least 2)"
        return out
    kappa = cohens_kappa(
        [int(r["human_correct"]) for r in rows], [int(r["judge_correct"]) for r in rows]
    )
    out["kappa"] = _r(kappa)
    out["verdict"] = (
        "acceptable (kappa >= 0.6)"
        if kappa >= 0.6
        else "WEAK (kappa < 0.6): judge scores must be read with caution"
    )
    return out


def summarize(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The full report: overall agreement, per run family, the suggestions the author changed,
    and the items whose runs got different verdicts."""
    families: dict[str, Any] = {}
    for fam in FAMILIES:
        fr = [r for r in rows if r["family"] == fam]
        agree = sum(r["human_correct"] == r["judge_correct"] for r in fr)
        d: dict[str, Any] = {"n": len(fr), "agree": agree, "disagree": len(fr) - agree}
        if len(fr) >= MIN_FAMILY_N:
            ci = wilson_interval(agree, len(fr))
            d["agreement"] = _r(agree / len(fr))
            d["agreement_ci95"] = [_r(ci[0]), _r(ci[1])] if ci else None
        else:
            d["note"] = f"counts only (n < {MIN_FAMILY_N})"
        families[fam] = d
    suggested = [r for r in rows if r.get("suggested") is not None]
    changed = sum(
        r["suggested"] != ("correct" if r["human_correct"] else "incorrect") for r in suggested
    )
    per_run: dict[str, dict[str, int]] = {}
    for r in rows:
        d2 = per_run.setdefault(r["run_name"], {"n": 0, "agree": 0})
        d2["n"] += 1
        d2["agree"] += int(r["human_correct"] == r["judge_correct"])
    return {
        "overall": compute_agreement(rows),
        "families": families,
        "suggestions": {
            "n": len(suggested),
            "kept": len(suggested) - changed,
            "changed": changed,
            "changed_share": _r(changed / len(suggested)) if suggested else None,
        },
        "items_given_by_several_runs": sum(int(r.get("n_runs") or 1) > 1 for r in rows),
        "items_whose_runs_got_different_verdicts": sum(
            r.get("verdicts_agree") is False for r in rows
        ),
        "per_run": dict(sorted(per_run.items())),
        "disagreements": [
            {
                "item": r.get("item"),
                "qid": r["qid"],
                "run": r["run_name"],
                "gold": r.get("gold"),
                "predicted": r.get("predicted"),
                "judge": "correct" if r["judge_correct"] else "incorrect",
                "author": "correct" if r["human_correct"] else "incorrect",
            }
            for r in rows
            if bool(r["human_correct"]) != bool(r["judge_correct"])
        ],
    }


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{100 * x:.1f}%"


def _cell(v: Any) -> str:
    """A Markdown table cell: one line, pipes escaped."""
    return "-" if v is None else " ".join(str(v).split()).replace("|", "\\|")


def write_tables(rows: Sequence[Mapping[str, Any]], out_dir: Path) -> list[Path]:
    """``judge_validation.md`` / ``.json``. Used by ``docrag judge-validate --score`` and by
    ``docrag report``, which rebuilds them from the rows stored in the results database."""
    rep = summarize(rows)
    o = rep["overall"]
    c = o["confusion"]
    ci = o["agreement_ci95"]
    md = [
        "# Judge validation",
        "",
        f"The author's labels vs the LLM judge's verdicts on {o['n']} distinct judged string "
        "answers sampled from every run (METHODOLOGY section 6).",
        "",
        f"- Raw agreement: **{_pct(o['agreement'])}** ({o['agree']}/{o['n']}; Wilson 95% CI "
        + (f"{_pct(ci[0])} to {_pct(ci[1])})" if ci else "n/a)"),
        f"- Cohen's kappa: **{o['kappa']}**  ({o['verdict']})",
        f"- Judge precision / recall vs the author: {o['judge_precision']} / {o['judge_recall']}",
        "",
        "| | judge: correct | judge: incorrect | total |",
        "|---|---:|---:|---:|",
        f"| author: correct | {c['tp']} | {c['fn']} | {c['tp'] + c['fn']} |",
        f"| author: incorrect | {c['fp']} | {c['tn']} | {c['fp'] + c['tn']} |",
        f"| total | {c['tp'] + c['fp']} | {c['fn'] + c['tn']} | {o['n']} |",
        "",
        "Agreement by run family (the run each item was drawn for):",
        "",
        "| family | n | agree | disagree | agreement (Wilson 95% CI) |",
        "|---|---:|---:|---:|---|",
    ]
    for fam, d in rep["families"].items():
        if "agreement" in d:
            lo, hi = d["agreement_ci95"]
            shown = f"{_pct(d['agreement'])} ({_pct(lo)} to {_pct(hi)})"
        else:
            shown = d["note"]
        md.append(f"| {fam} | {d['n']} | {d['agree']} | {d['disagree']} | {shown} |")
    s = rep["suggestions"]
    md += [
        "",
        f"- Pre-screen suggestions: the author kept {s['kept']} and changed {s['changed']} of "
        f"{s['n']} ({_pct(s['changed_share'])} changed).",
        f"- Items given by more than one run: {rep['items_given_by_several_runs']}; items whose "
        f"runs got different verdicts: {rep['items_whose_runs_got_different_verdicts']}.",
        "",
    ]
    if rep["disagreements"]:
        md += [
            "Disagreements (the author's label vs the judge's verdict, for the run the item was "
            "drawn for):",
            "",
            "| item | question | run | gold | prediction | judge | author |",
            "|---|---|---|---|---|---|---|",
        ]
        md += [
            "| "
            + " | ".join(
                _cell(d[k]) for k in ("item", "qid", "run", "gold", "predicted", "judge", "author")
            )
            + " |"
            for d in rep["disagreements"]
        ]
        md.append("")
    elif rows:
        md += ["No disagreements.", ""]
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path, md_path = out_dir / "judge_validation.json", out_dir / "judge_validation.md"
    json_path.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    md_path.write_text("\n".join(md), encoding="utf-8")
    return [md_path, json_path]


def rows_from_db(db_path: Path | None = None) -> list[dict[str, Any]]:
    """The scored items stored in the results database, with each run's family."""
    out = []
    for r in results_db.fetch_judge_validation(db_path):
        r = dict(r)
        r["family"] = run_family({"run_name": r["run_name"], "config": r.pop("config")})
        out.append(r)
    return out


def score(
    out_dir: Path | None = None,
    db_path: Path | None = None,
    tables_dir: Path | None = None,
    prescreen_path: Path | None = None,
) -> tuple[dict[str, Any], list[Path]]:
    """Join the verdicts to the stored labels and suggestions, store the scored items in the
    results database (``docrag report`` rebuilds the tables from them) and write the tables."""
    out_dir = out_dir or validation_dir()
    items, manifest = load_sample(out_dir)
    labels = load_labels(out_dir / LABELS_FILE)
    pre = prescreen_path or out_dir / PRESCREEN_FILE
    recs = load_prescreen(pre, items, manifest["sha256"]) if pre.exists() else {}
    rows = join_verdicts(items, labels, recs, db_path)
    results_db.replace_judge_validation(rows, db_path)
    paths = write_tables(rows, tables_dir or get_settings().results_dir / "tables")
    return summarize(rows), paths
