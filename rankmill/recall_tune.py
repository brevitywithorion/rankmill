"""Optional training-recall floor, independent of existing checkpoint formats."""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from statistics import fmean
from time import monotonic

from .data import fingerprint, judgments, read_rows
from .experiment import compare_run, engine_id, evaluate, save
from .ranking import Index, Recipe
from .strategy import propose

SELECTION = "baseline-recall-v1"


def metadata(folder, seed):
    selector = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    return dict(dataset=fingerprint(folder), seed=seed,
                engine=f"{engine_id()}:{selector}", selection=SELECTION)


def load_checkpoint(folder, state):
    run = json.loads(state.read_text())
    if run.get("selection") != SELECTION:
        raise ValueError("selection rule changed; use another output directory")
    if any(run.get(k) != v for k, v in metadata(folder, run["seed"]).items()):
        raise ValueError("dataset or engine changed; use another output directory")
    return run


def tune_recall(folder, out, trials, seed):
    if seed < 0 or trials < 1:
        raise ValueError("seed must be nonnegative and trials must be positive")
    state = out / "run.json"
    if (out / "night.sqlite").exists():
        raise ValueError("use a separate output directory for tune")
    run = load_checkpoint(folder, state) if state.exists() else {**metadata(folder, seed), "trials": []}
    if run["seed"] != seed:
        raise ValueError("seed changed; use another output directory")
    out.mkdir(parents=True, exist_ok=True)
    rows = run["trials"]
    if len(rows) >= trials:
        raise ValueError(
            f"{out} already has {len(rows)} trials (cap {trials}); "
            f"raise --trials above {len(rows)} or use another output directory"
        )
    floor = rows[0]["recall"] if rows else None
    history = {Recipe(**row["recipe"]): row["ndcg"] if row["recall"] >= floor else float("-inf")
               for row in rows}
    docs = read_rows(folder / "corpus.jsonl")
    queries = read_rows(folder / "queries.jsonl")
    labels = judgments(folder / "qrels/train.tsv", docs, queries)
    print(f"{len(docs)} documents | {len(labels)} training queries", flush=True)
    index = Index(docs)
    features = {q: index.prepare(queries[q]["text"]) for q in labels}
    for number in range(len(rows) + 1, trials + 1):
        recipe = propose(history.copy(), seed)
        started = monotonic()
        ndcg, recall = map(fmean, zip(*evaluate(index, features, labels, recipe).values()))
        if floor is None:
            floor = recall
            run["baseline_recall"] = recall
        admitted = recall >= floor
        kept = admitted and ndcg > max(history.values(), default=-1)
        history[recipe] = ndcg if admitted else float("-inf")
        rows.append(dict(trial=number, recipe=asdict(recipe), ndcg=ndcg, recall=recall,
                         seconds=round(monotonic()-started, 3), kept=kept))
        run["best"] = asdict(max(history, key=history.get))
        save(state, run)
        print(f"{number:3d}  nDCG@10 {ndcg:.5f}  recall@10 {recall:.5f}  "
              f"{'keep' if kept else 'skip'}  {recipe}", flush=True)
    save(out / "recipe.json", run["best"])


def compare_recall_if_used(folder, out, *, redact_queries=False):
    state = out / "run.json"
    if not state.exists() or json.loads(state.read_text()).get("selection") != SELECTION:
        return False
    run = load_checkpoint(folder, state)
    compare_run(folder, out, run, Recipe(**run["best"]), redact_queries=redact_queries)
    return True
