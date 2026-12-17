import json
import sys
from src.rules import ClauseRules


def evaluate(rows):
    rules = ClauseRules()
    tp = fp = fn = 0
    for row in rows:
        gold = set(row["labels"])
        found = {c["type"] for c in rules.analyze_legal_clauses(row["text"])}
        tp += len(found & gold)
        fp += len(found - gold)
        fn += len(gold - found)
    if not tp + fn:
        raise ValueError("No reference clauses")
    return {"precision": tp / (tp + fp) if tp + fp else 0,
            "recall": tp / (tp + fn), "f1": 2 * tp / (2 * tp + fp + fn)}


if __name__ == "__main__":
    with open(sys.argv[1], encoding="utf8") as source:
        print(json.dumps(evaluate(map(json.loads, source))))
