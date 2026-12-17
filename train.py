"""Fit a transparent binary text baseline on independently labeled documents."""
import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path


def tokens(text):
    return re.findall(r"\w+", text.casefold())


def train(rows):
    counts = [Counter(), Counter()]
    prior = [0, 0]
    for row in rows:
        label = row["label"]
        if label not in (0, 1):
            raise ValueError("Expected binary labels")
        prior[label] += 1
        counts[label].update(tokens(row["text"]))
    if not all(prior):
        raise ValueError("Both classes required")
    vocab = sorted(set(counts[0]) | set(counts[1]))
    if not vocab:
        raise ValueError("No training tokens")
    totals = [sum(c.values()) + len(vocab) for c in counts]
    weights = {w: math.log((counts[1][w] + 1) * totals[0] /
                           ((counts[0][w] + 1) * totals[1])) for w in vocab}
    return {"bias": math.log(prior[1] / prior[0]), "weights": weights}


def predict(model, text):
    return int(model["bias"] + sum(model["weights"].get(w, 0) for w in tokens(text)) > 0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train_jsonl", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.train_jsonl.read_text().splitlines()]
    args.output.write_text(json.dumps(train(rows), sort_keys=True))
