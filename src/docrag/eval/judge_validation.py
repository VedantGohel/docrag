"""Judge validation: human labels for a sample of judged answers -> Cohen's kappa.

``sample_for_validation`` draws a seeded sample of judged (string-answer) question results from
a run; ``run_labeling`` is a resumable CLI where the human marks each prediction correct or
incorrect *without seeing the judge's verdict*; ``compute_kappa`` compares the two.
"""

from __future__ import annotations

import json
import random
from collections.abc import Callable
from pathlib import Path
from typing import Any

from rich.panel import Panel
from rich.prompt import Prompt

from docrag.config import get_settings
from docrag.eval import results_db
from docrag.eval.metrics import cohens_kappa
from docrag.utils.logging import get_console

console = get_console()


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
) -> dict[str, dict[str, Any]]:
    settings = get_settings()
    labels_path = labels_path or (settings.eval_dir / f"judge_labels_{run_hash}.json")
    ask = ask or (lambda prompt, **kw: Prompt.ask(prompt, **kw))
    sample = sample_for_validation(run_hash, n, seed, db_path)
    labels = load_labels(labels_path)
    pending = [r for r in sample if r["qid"] not in labels]
    console.print(
        f"run {run_hash}: {len(sample)} judged answers sampled, {len(pending)} pending. Keys: [y]es correct, [n]o incorrect, [s]kip, [q]uit"
    )
    for i, r in enumerate(pending, start=1):
        body = f"[bold]{r['qid']}[/bold]  ({r['category']}, {r['answer_type']})\n\n[cyan]gold:[/cyan] {r['gold']}\n[green]predicted:[/green] {r['predicted']}"
        console.print(Panel(body, title=f"[{i}/{len(pending)}]", border_style="blue"))
        key = (
            ask("is the prediction correct?", choices=["y", "n", "s", "q"], default="y")
            .strip()
            .lower()
        )
        if key == "q":
            break
        if key == "s":
            continue
        labels[r["qid"]] = {
            "human_correct": key == "y",
            "judge_correct": bool(r["judge_score"]),
            "labeler": labeler,
        }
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
    results_db.replace_judge_labels(run_hash, labels, db_path)
    return write_tables(results_db.fetch_judge_labels(db_path), out_dir)[0]
