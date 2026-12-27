"""
Train and test the check of AI answers.

    git clone --depth 1 https://github.com/ParticleMedia/RAGTruth benchmarks/data/RAGTruth
    python benchmarks/train_answers.py          # train, test, and write the model
    python benchmarks/train_answers.py --test   # only test the shipped model

RAGTruth (MIT license) holds about 18,000 answers of six language models to
questions, summaries and descriptions of businesses. People marked every
passage that the given sources do not support. The authors' test split, 450
sources with all their answers, is never used for training.

Language models seldom contradict a source bluntly, so plain contradictions
are rare in this data. Copies of supported sentences with a changed number, a
swapped name or a turned meaning, and sentences about something else, are
therefore added to the training rows.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from aegis.answers import checker
from aegis.answers.features import FEATURES, Sources, sentence_features, split_sentences

DATA = Path(__file__).parent / "data" / "RAGTruth" / "dataset"
#: More of these can only raise the risk, or only lower it. This keeps the
#: model sensible on subjects it was not trained on.
RAISES = {
    "missing", "missing_weight", "worst_missing", "missing_count", "pairs_missing", "pairs_near_missing",
    "numbers_missing", "numbers_missing_share", "names_missing", "names_missing_share", "answer_missing",
    "answer_missing_max", "negation_flip", "number_conflict",
}
LOWERS = {"best_window", "best_two", "number_context", "name_context", "best_sentence"}


def load() -> list[dict]:
    if not DATA.exists():
        raise SystemExit(__doc__)
    sources = {}
    for line in (DATA / "source_info.jsonl").open(encoding="utf-8"):
        item = json.loads(line)
        info, kind = item["source_info"], item["task_type"]
        sources[item["source_id"]] = {
            "task": kind,
            "source": info["passages"] if kind == "QA" else info if kind == "Summary" else json.dumps(info),
            "question": info["question"] if kind == "QA" else "",
        }
    rows = [json.loads(line) for line in (DATA / "response.jsonl").open(encoding="utf-8")]
    return [{**row, **sources[row["source_id"]]} for row in rows if row["quality"] == "good"]


def prepare(row: dict) -> tuple[np.ndarray, list[bool]]:
    spans, X, _ = sentence_features(row["response"], Sources.build(row["source"]), row["question"])
    return X, [any(label["start"] < b and label["end"] > a for label in row["labels"]) for a, b in spans]


def spoil(sentence: str, names: list[str], rng: random.Random) -> str | None:
    """Return the sentence with one planted mistake."""
    ways = ["number", "name", "negation"]
    rng.shuffle(ways)
    for way in ways:
        if way == "number" and (found := list(re.finditer(r"\d+", sentence))):
            match = rng.choice(found)
            old = int(match.group()[:9])
            new = max(old + rng.choice([-1, 1]) * rng.randint(1, max(3, old // 2)), 1)
            if new != old:
                return sentence[: match.start()] + str(new) + sentence[match.end():]
        if way == "name" and names and (found := list(re.finditer(r"(?<=[a-z] )[A-Z][a-z]{2,}", sentence))):
            match = rng.choice(found)
            new_name = rng.choice(names)
            if new_name.lower() not in sentence.lower():
                return sentence[: match.start()] + new_name + sentence[match.end():]
        if way == "negation":
            changed = re.sub(r"\b(is|are|was|were|can|will|has|have|does|do|should) (?!not\b)", r"\1 not ", sentence, count=1)
            if re.search(r"\bnot\b", sentence) and rng.random() < 0.8:
                changed = re.sub(r"\bnot ", "", sentence, count=1)
            if changed != sentence:
                return changed
    return None


def prepare_spoiled(task: tuple[dict, list[str], str, int]) -> tuple[np.ndarray, list[bool]] | None:
    """Plant one mistake in an answer. Only the changed sentence is wrong."""
    row, names, foreign, seed = task
    rng = random.Random(seed)
    good = [
        (a, b) for a, b in split_sentences(row["response"])
        if not any(label["start"] < b and label["end"] > a for label in row["labels"])
        and not re.search(r"passage|provided", row["response"][a:b])
    ]
    if not good:
        return None
    a, b = rng.choice(good)
    sentence = row["response"][a:b]
    if (changed := spoil(sentence, names, rng)) is None:
        return None
    # Each sentence as an answer of its own, with several correct ones, so that
    # short answers are not suspicious in themselves.
    sources = Sources.build(row["source"])
    X_bad = sentence_features(changed, sources, row["question"])[1]
    if len(X_bad) != 1:
        return None
    # A sentence about something else, alone and after a correct one
    X_foreign = [
        sentence_features(text, sources, row["question"])[1][-1:] for text in (foreign, f"{sentence} {foreign}")
    ]
    correct = [sentence, *(row["response"][a:b] for a, b in rng.sample(good, min(5, len(good))))]
    X_good = [X for text in correct if len(X := sentence_features(text, sources, row["question"])[1]) == 1]
    return np.vstack([X_bad, X_good[0], *X_foreign, *X_good[1:]]), [True, False, True, True, *[False] * (len(X_good) - 1)]


def export(model: HistGradientBoostingClassifier) -> None:
    """Write the trees as plain arrays."""
    parts: dict[str, list[np.ndarray]] = {k: [] for k in ("feature", "threshold", "left", "right", "value")}
    roots, offset = [], 0
    for (tree,) in model._predictors:
        nodes = tree.nodes
        inner = ~nodes["is_leaf"].astype(bool)
        roots.append(offset)
        parts["feature"].append(nodes["feature_idx"].astype(np.int16))
        parts["threshold"].append(nodes["num_threshold"].astype(np.float64))
        for side in ("left", "right"):
            parts[side].append(np.where(inner, nodes[side].astype(np.int64) + offset, -1).astype(np.int32))
        parts["value"].append(nodes["value"].astype(np.float32))
        offset += len(nodes)
    np.savez_compressed(
        checker._MODEL_FILE,
        features=np.array(FEATURES), roots=np.array(roots, np.int32),
        start=float(np.ravel(model._baseline_prediction)[0]),
        **{k: np.concatenate(v) for k, v in parts.items()},
    )
    checker._model.cache_clear()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--test", action="store_true", help="do not train")
    only_test = parser.parse_args().test
    rows = load()
    with ProcessPoolExecutor() as pool:
        prepared = list(pool.map(prepare, rows, chunksize=100))
        names = sorted({m for row in rows for m in re.findall(r"(?<=[a-z] )[A-Z][a-z]{3,}", row["response"])})
        shuffled = random.Random(0)
        foreign = [
            row["response"][a:b] for row in rows for a, b in split_sentences(row["response"])[1:3] if 30 < b - a < 200
        ]
        spoiled = list(pool.map(
            prepare_spoiled, [(row, shuffled.sample(names, 5), shuffled.choice(foreign), i) for i, row in enumerate(rows)], chunksize=100
        ))
    is_test = np.array([row["split"] == "test" for row in rows])

    if not only_test:
        chosen = [p for p, t in zip(prepared, is_test, strict=True) if not t]
        model = HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.06, l2_regularization=1, min_samples_leaf=40, random_state=0,
            monotonic_cst=[1 if f in RAISES else -1 if f in LOWERS else 0 for f in FEATURES],
        )
        chosen += [p for p, t in zip(spoiled, is_test, strict=True) if p and not t]
        X = np.vstack([p[0] for p in chosen])
        model.fit(X, np.concatenate([p[1] for p in chosen]))
        export(model)
        assert np.allclose(checker._model().probability(X[:2000]), model.predict_proba(X[:2000])[:, 1], atol=1e-5)

    test = [(row, *p) for row, p, t in zip(rows, prepared, is_test, strict=True) if t]
    risks = [checker._model().probability(X) for _, X, _ in test]
    y = np.concatenate([marks for _, _, marks in test])
    print(f"{len(y):,} sentences of {len(test):,} unseen answers. Ranks an unsupported sentence "
          f"above a supported one: {roc_auc_score(y, np.concatenate(risks)):.1%}")
    wrong = np.array([bool(row["labels"]) for row, _, _ in test])
    risk = np.array([r.max(initial=0) for r in risks])
    task = np.array([row["task"] for row, _, _ in test])
    for name, chosen in (("All answers", slice(None)), *((t, task == t) for t in sorted(set(task)))):
        bad, r = wrong[chosen], risk[chosen]
        print(f"\n{name}: {len(bad):,}, of which {bad.mean():.0%} have a mistake. Ranking: {roc_auc_score(bad, r):.1%}")
        for strictness, limit in (*checker.STRICTNESS.items(), ("reject", checker.REJECT_ABOVE)):
            flagged = r >= limit
            print(f"  {strictness:<9} flags {flagged.mean():4.0%}, finds {flagged[bad].mean():4.0%} of the wrong answers; "
                  f"{bad[flagged].mean():4.0%} of the flagged are wrong, {bad[~flagged].mean():4.0%} of the others")

    pairs = np.array([
        checker._model().probability(p[0][:4]) for p, t in zip(spoiled, is_test, strict=True) if p and t
    ])
    print(f"\nPlanted mistakes: {len(pairs):,} supported sentences, a spoiled copy of each, and a sentence about something else")
    for strictness, limit in checker.STRICTNESS.items():
        print(f"  {strictness:<9} finds {(pairs[:, 0] >= limit).mean():4.0%} of the spoiled and "
              f"{(pairs[:, 2] >= limit).mean():4.0%} of the unrelated ones, and flags {(pairs[:, 1] >= limit).mean():4.0%} of the correct ones")


if __name__ == "__main__":
    main()
