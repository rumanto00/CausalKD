"""Run with Python 3 and the corrected CESNET edge/test/eval.json as argument.
Descriptive ring summaries for Table VII. No retraining or sample exclusions.
The evaluator uses the same ring order across seeds and loads.
"""
import json
import statistics
import sys

with open(sys.argv[1], encoding="utf-8") as source:
    records = json.load(source)
loss_sets = []
for load in (2.5, 3.0, 3.5):
    for seed in (14, 15, 16):
        record, = [r for r in records if r["load"] == load and
                   r["policy"] == "kd_total" and r["net"] == f"s{seed}.pt"]
        assert len(record["node"]) == 60 and all(len(row) == 8 for row in record["node"])
        scores = [statistics.mean(row) for row in record["node"]]
        loss_sets.append({i for i, x in enumerate(scores) if x < 0})
        print(load, seed, sum(x > 0 for x in scores), statistics.mean(scores),
              statistics.median(scores), min(scores), statistics.mean(sorted(scores)[:3]))
print("Common loss rings (zero-based)", sorted(set.intersection(*loss_sets)))
