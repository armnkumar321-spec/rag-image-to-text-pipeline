"""Step 8 - Evaluation on the golden test set (K = 3).

golden_test_set.csv columns: question, reference_answer, reference_page, should_refuse

Metrics
    Hit Rate@3          answerable questions whose reference page is in the top-3 chunks
    MRR                 mean of 1 / rank of the first chunk from the reference page (0 if none)
    Answer Correctness  answerable questions whose answer covers >= 50% of the reference
                        answer's key words (refusing an answerable question counts as wrong)
    Faithfulness        for answers given, share of answer words found in the retrieved
                        context (1.0 = nothing invented)
    Refusal Rate        should-refuse questions that were correctly refused
"""

from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Dict, List

from .retriever import tokenize

CORRECT_RECALL = 0.5


def load_golden(path: Path) -> List[dict]:
    with path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["should_refuse"] = r["should_refuse"].strip().lower() in ("1", "true", "yes")
        r["reference_page"] = int(r["reference_page"]) if r["reference_page"].strip() else None
    return rows


def _recall(reference: str, answer: str) -> float:
    ref = set(tokenize(reference))
    return len(ref & set(tokenize(answer))) / len(ref) if ref else 0.0


def _faithfulness(answer: str, context: str) -> float:
    ans = set(tokenize(re.sub(r"\(page[^)]*\)", "", answer, flags=re.I)))
    return len(ans & set(tokenize(context))) / len(ans) if ans else 1.0


def evaluate(golden: List[dict], retrieve, generator) -> Dict:
    rows, hits_at_k, rr, correct, faith, refused_ok = [], [], [], [], [], []
    for g in golden:
        hits = retrieve(g["question"])
        ans = generator.answer(g["question"], hits)
        pages = [h.chunk.page_number for h in hits]
        context = " ".join(h.chunk.text for h in hits)
        row = {"question": g["question"], "should_refuse": g["should_refuse"],
               "retrieved_pages": " ".join(map(str, pages)), "answer": ans.text,
               "refused": ans.refused}
        if g["should_refuse"]:
            refused_ok.append(1.0 if ans.refused else 0.0)
            row.update(hit=None, rr=None, correct=None)
        else:
            ref = g["reference_page"]
            rank = next((i + 1 for i, p in enumerate(pages) if p == ref), None)
            hits_at_k.append(1.0 if rank else 0.0)
            rr.append(1.0 / rank if rank else 0.0)
            ok = (not ans.refused) and _recall(g["reference_answer"], ans.text) >= CORRECT_RECALL
            correct.append(1.0 if ok else 0.0)
            row.update(hit=bool(rank), rr=round(rr[-1], 3), correct=ok)
        f = None if ans.refused else _faithfulness(ans.text, context)
        if f is not None:
            faith.append(f)
        row["faithfulness"] = None if f is None else round(f, 3)
        rows.append(row)

    mean = lambda xs: round(sum(xs) / len(xs), 3) if xs else 0.0
    return {"rows": rows, "metrics": {
        "Hit Rate@3": mean(hits_at_k), "MRR": mean(rr), "Answer Correctness": mean(correct),
        "Faithfulness": mean(faith), "Refusal Rate": mean(refused_ok)}}


def write_results(path: Path, results: Dict[str, Dict]) -> None:
    """results.csv: one summary row per pipeline + one row per question per pipeline."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        names = list(next(iter(results.values()))["metrics"])
        w.writerow(["pipeline", *names])
        for pipe, res in results.items():
            w.writerow([pipe, *[res["metrics"][n] for n in names]])
        w.writerow([])
        w.writerow(["pipeline", "question", "should_refuse", "retrieved_pages", "hit@3", "reciprocal_rank",
                    "correct", "faithfulness", "refused", "answer"])
        for pipe, res in results.items():
            for r in res["rows"]:
                w.writerow([pipe, r["question"], r["should_refuse"], r["retrieved_pages"], r["hit"],
                            r["rr"], r["correct"], r["faithfulness"], r["refused"], r["answer"]])
