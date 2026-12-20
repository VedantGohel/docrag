"""Judge validation: human labels for a sample of judged answers -> Cohen's kappa.

``sample_for_validation`` draws a seeded sample of judged (string-answer) question results from
a run; ``run_labeling`` is a resumable CLI where the human marks each prediction correct or
incorrect *without seeing the judge's verdict*; ``compute_kappa`` compares the two.

Assist mode (as ``eval-review --assist``, PROGRESS.md D53): a pre-screen file holds one
suggested label per sampled item with its reasons and evidence, made from the blind view of the
item (question, gold answer, prediction; ``write_blind_sample``), never from the judge's verdict.
``--assist`` shows the suggestion; the author types every label (Enter alone does nothing) and
only the author's labels are stored.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from collections.abc import Callable, Mapping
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

JUDGE_PRESCREEN_FILE = "judge_prescreen.jsonl"
LABEL_KEYS = ["y", "n", "s", "q"]  # correct, incorrect, skip, quit


class JudgePrescreenRecord(StrictModel):
    """A suggested label for one sampled answer, made without the judge's verdict."""

    item: str  # the sampled item's key (its qid)
    suggestion: Literal["correct", "incorrect"]
    reasons: list[str] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)
    by: str = "prescreen"
    at: str = ""


def load_prescreen(path: Path) -> dict[str, JudgePrescreenRecord]:
    recs = [
        JudgePrescreenRecord.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return {r.item: r for r in recs}


BLIND_FIELDS = ("qid", "category", "answer_type", "gold", "predicted")


def blind_view(row: Mapping[str, Any], question: str | None) -> dict[str, Any]:
    """What a pre-screen may see of a sampled answer: never the judge's score or rationale."""
    out = {k: row.get(k) for k in BLIND_FIELDS}
    out["item"] = row.get("item") or row["qid"]
    out["question"] = question
    return out


def write_blind_sample(
    run_hash: str,
    path: Path,
    questions: Mapping[str, str],
    n: int = 50,
    seed: int = 42,
    db_path: Path | None = None,
    pooled: bool = False,
) -> Path:
    """The sample ``run_labeling`` will show, without the judge's verdicts: the input of the
    pre-screen."""
    sample = (
        sample_pooled(n, seed, db_path=db_path)
        if pooled
        else sample_for_validation(run_hash, n, seed, db_path)
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(
            json.dumps(blind_view(r, questions.get(r["qid"])), ensure_ascii=False) + "\n"
            for r in sample
        ),
        encoding="utf-8",
    )
    return path


def _ask_label(ask: Callable[..., str], assist: bool) -> str:
    """The author's key. Assist mode has no default: Enter alone (or any other key) asks again."""
    if not assist:
        return ask("is the prediction correct?", choices=LABEL_KEYS, default="y").strip().lower()
    while True:
        key = ask("is the prediction correct?", choices=LABEL_KEYS).strip().lower()
        if key in LABEL_KEYS:
            return key
        console.print("type y, n, s or q (Enter alone does nothing)", markup=False)


def _panel_body(
    row: Mapping[str, Any], question: str | None, rec: JudgePrescreenRecord | None
) -> str:
    body = (
        f"[bold]{escape(str(row['qid']))}[/bold]  ({row['category']}, {row['answer_type']})\n\n"
        + (f"[magenta]question:[/magenta] {escape(question)}\n" if question else "")
        + f"[cyan]gold:[/cyan] {escape(str(row['gold']))}\n"
        f"[green]predicted:[/green] {escape(str(row['predicted']))}"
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


def sample_for_validation(
    run_hash: str, n: int = 50, seed: int = 42, db_path: Path | None = None
) -> list[dict[str, Any]]:
    rows = [
        r
        for r in results_db.fetch_question_results(run_hash, db_path)
        if r.get("judge_score") is not None
    ]
    rng = random.Random(seed)
    rng.shuffle(rows)
    return sorted(rows[:n], key=lambda r: r["qid"])


def item_key(qid: str, predicted: Any) -> str:
    """One distinct judged answer: the question and the exact prediction. The judge's reply is
    cached by its exact prompt, so arms that gave the same answer got the same verdict."""
    digest = hashlib.sha256(str(predicted or "").strip().encode("utf-8")).hexdigest()[:10]
    return f"{qid}:{digest}"


def sample_pooled(
    n: int = 50,
    seed: int = 42,
    per_run_cap: int = 3,
    db_path: Path | None = None,
    include_stub: bool = False,
) -> list[dict[str, Any]]:
    """A seeded sample of distinct judged answers from every run in the database: identical
    (question, prediction) pairs are one item; each item is credited to one of the runs that
    gave it (a seeded choice), at most ``per_run_cap`` items per run; the item records every
    run that gave it and whether their verdicts agree."""
    runs = sorted(
        (r for r in results_db.fetch_runs(db_path) if include_stub or not r.get("stub")),
        key=lambda r: r["run_name"],
    )
    items: dict[str, dict[str, Any]] = {}
    for r in runs:
        for q in results_db.fetch_question_results(r["run_hash"], db_path):
            if q.get("judge_score") is None:
                continue
            k = item_key(q["qid"], q["predicted"])
            producer = (r["run_name"], r["run_hash"], q["judge_score"])
            if k in items:
                items[k]["producers"].append(producer)
            else:
                items[k] = {**q, "item": k, "producers": [producer]}
    rng = random.Random(seed)
    keys = sorted(items)
    rng.shuffle(keys)
    taken: list[dict[str, Any]] = []
    per_run: Counter[str] = Counter()
    for k in keys:
        it = items[k]
        name, run_hash, score = it["producers"][rng.randrange(len(it["producers"]))]
        if per_run[name] >= per_run_cap:
            continue
        per_run[name] += 1
        it |= {
            "run_name": name,
            "run_hash": run_hash,
            "judge_score": score,
            "runs": sorted({p[0] for p in it["producers"]}),
            "verdicts_agree": len({p[2] for p in it["producers"]}) == 1,
        }
        taken.append(it)
        if len(taken) == n:
            break
    return sorted(taken, key=lambda it: it["item"])


def load_labels(path: Path) -> dict[str, dict[str, Any]]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def save_labels(path: Path, labels: dict[str, dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(labels, indent=1), encoding="utf-8")


def run_labeling(
    run_hash: str,
    n: int = 50,
    seed: int = 42,
    labeler: str = "human",
    ask: Callable[..., str] | None = None,
    db_path: Path | None = None,
    labels_path: Path | None = None,
    questions: Mapping[str, str] | None = None,
    assist: bool = False,
    prescreen_path: Path | None = None,
    pooled: bool = False,
) -> dict[str, dict[str, Any]]:
    """Label the sample; ``pooled``: the distinct judged answers of every run
    (:func:`sample_pooled`), keyed by item, else ``run_hash``'s answers keyed by qid."""
    settings = get_settings()
    name = "pooled" if pooled else run_hash
    labels_path = labels_path or (settings.eval_dir / f"judge_labels_{name}.json")
    ask = ask or (lambda prompt, **kw: Prompt.ask(prompt, **kw))
    questions = questions or {}
    recs: dict[str, JudgePrescreenRecord] = {}
    if assist:
        prescreen_path = prescreen_path or (settings.eval_dir / JUDGE_PRESCREEN_FILE)
        if not prescreen_path.exists():
            raise FileNotFoundError(f"--assist needs the pre-screen file {prescreen_path}")
        recs = load_prescreen(prescreen_path)
    sample = (
        sample_pooled(n, seed, db_path=db_path)
        if pooled
        else sample_for_validation(run_hash, n, seed, db_path)
    )

    def key(r: Mapping[str, Any]) -> str:
        return str(r["item"]) if pooled else str(r["qid"])

    if assist and (missing := [key(r) for r in sample if key(r) not in recs]):
        raise ValueError(
            f"the pre-screen has no suggestion for {len(missing)} items: {missing[:5]}"
        )
    labels = load_labels(labels_path)
    pending = [r for r in sample if key(r) not in labels]
    console.print(
        f"{'all runs' if pooled else 'run ' + run_hash}: {len(sample)} judged answers sampled, {len(pending)} pending. Keys: "
        "[y]es correct, [n]o incorrect, [s]kip, [q]uit"
        + ("; assist mode: type every label (Enter alone does nothing)" if assist else ""),
        markup=False,
    )
    for i, r in enumerate(pending, start=1):
        body = _panel_body(r, questions.get(r["qid"]), recs.get(key(r)))
        console.print(Panel(body, title=f"[{i}/{len(pending)}]", border_style="blue"))
        typed = _ask_label(ask, assist)
        if typed == "q":
            break
        if typed == "s":
            continue
        rec: dict[str, Any] = {
            "human_correct": typed == "y",
            "judge_correct": bool(r["judge_score"]),
            "labeler": labeler,
        }
        if pooled:
            rec |= {"qid": r["qid"], "run_hash": r["run_hash"], "runs": r["runs"]}
            rec["verdicts_agree"] = r["verdicts_agree"]
        if assist:  # what was suggested (agreement counts); never the label itself
            rec["suggested"] = recs[key(r)].suggestion
        labels[key(r)] = rec
        save_labels(labels_path, labels)
    save_labels(labels_path, labels)
    report = compute_kappa(labels)
    console.print_json(json.dumps(report))
    return labels


def compute_kappa(labels: dict[str, dict[str, Any]]) -> dict[str, Any]:
    pairs = [(int(v["human_correct"]), int(v["judge_correct"])) for v in labels.values()]
    if len(pairs) < 2:
        return {
            "n": len(pairs),
            "kappa": None,
            "agreement": None,
            "judge_precision": None,
            "judge_recall": None,
            "confusion": None,
            "verdict": "not enough labels (need at least 2)",
        }
    human = [p[0] for p in pairs]
    judge = [p[1] for p in pairs]
    agreement = sum(1 for h, j in pairs if h == j) / len(pairs)
    kappa = cohens_kappa(human, judge)
    tp = sum(1 for h, j in pairs if h == 1 and j == 1)
    fp = sum(1 for h, j in pairs if h == 0 and j == 1)
    fn = sum(1 for h, j in pairs if h == 1 and j == 0)
    tn = sum(1 for h, j in pairs if h == 0 and j == 0)
    return {
        "n": len(pairs),
        "kappa": round(kappa, 3),
        "agreement": round(agreement, 3),
        "judge_precision": round(tp / (tp + fp), 3) if tp + fp else None,
        "judge_recall": round(tp / (tp + fn), 3) if tp + fn else None,
        "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "verdict": "acceptable (kappa >= 0.6)"
        if kappa >= 0.6
        else "WEAK (kappa < 0.6): judge scores must be read with caution",
    }


def write_tables(labels_by_run: dict[str, dict[str, dict[str, Any]]], out_dir: Path) -> list[Path]:
    """``judge_validation.md`` / ``.json`` for the labeled runs (one block per run).

    Used by ``docrag judge-validate`` and by ``docrag report``, which regenerates the files
    from the labels stored in the results database.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    reports = []
    md = ["# Judge validation", ""]
    if len(labels_by_run) > 1:  # a pooled sample: one kappa over every labeled answer
        pooled = {f"{rh}:{q}": v for rh, group in labels_by_run.items() for q, v in group.items()}
        rep = compute_kappa(pooled)
        rep["run_hash"] = "pooled"
        reports.append(rep)
        md += [
            f"Pooled over {len(labels_by_run)} runs: human labels vs LLM-judge verdicts on "
            f"{rep['n']} distinct sampled string answers.",
            "",
            f"- Cohen's kappa: **{rep['kappa']}**  ({rep['verdict']})",
            f"- Raw agreement: {rep['agreement']}",
            f"- Judge precision / recall vs human: {rep['judge_precision']} / {rep['judge_recall']}",
            f"- Confusion (human=rows correct/incorrect, judge=cols): {rep['confusion']}",
            "",
            "Per run (items credited to it):",
            "",
        ]
    for run_hash, labels in sorted(labels_by_run.items()):
        rep = compute_kappa(labels)
        rep["run_hash"] = run_hash
        reports.append(rep)
        md += [
            f"Run: `{run_hash}`. Human labels vs LLM-judge verdicts on {rep['n']} sampled string-answer questions.",
            "",
            f"- Cohen's kappa: **{rep['kappa']}**  ({rep['verdict']})",
            f"- Raw agreement: {rep['agreement']}",
            f"- Judge precision / recall vs human: {rep['judge_precision']} / {rep['judge_recall']}",
            f"- Confusion (human=rows correct/incorrect, judge=cols): {rep['confusion']}",
            "",
        ]
    json_path, md_path = out_dir / "judge_validation.json", out_dir / "judge_validation.md"
    json_path.write_text(json.dumps({"runs": reports}, indent=2), encoding="utf-8")
    md_path.write_text("\n".join(md), encoding="utf-8")
    return [md_path, json_path]


def write_report(
    labels: dict[str, dict[str, Any]],
    run_hash: str,
    out_dir: Path | None = None,
    db_path: Path | None = None,
) -> Path:
    """Store the labels in the results DB (so ``docrag report`` can regenerate the table) and
    write the kappa report for every labeled run."""
    out_dir = out_dir or (get_settings().results_dir / "tables")
    if run_hash == "pooled":  # each item under the run it was credited to, keyed by qid there
        by_run: dict[str, dict[str, dict[str, Any]]] = {}
        for v in labels.values():
            by_run.setdefault(v["run_hash"], {})[v["qid"]] = v
        for rh, group in by_run.items():
            results_db.replace_judge_labels(rh, group, db_path)
    else:
        results_db.replace_judge_labels(run_hash, labels, db_path)
    return write_tables(results_db.fetch_judge_labels(db_path), out_dir)[0]
