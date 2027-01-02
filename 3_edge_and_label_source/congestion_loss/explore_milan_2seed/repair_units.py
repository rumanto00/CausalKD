"""Repair the 10x unit mislabel in per-seed ablation JSONs (DEV-ONLY bookkeeping fix).

run_ops (verbatim from stage/mec_fix.py) returns backlog and p95 ALREADY in minutes
(Q = stack(qs) * 10. inside run_ops). run_ablation.py (seeds 31 and 32) mistakenly
multiplied by 10 AGAIN when filling backlog_mean_minutes / p95_*_minutes, so:
  recorded backlog_mean_slots        = TRUE minutes (mislabeled)
  recorded backlog_mean_minutes      = 10 x TRUE minutes (wrong)
Rollouts, utilities, node vectors, harmed counts, worst-site deltas are unaffected
(verified: seed 31 kd_total/rule d-util, harmed, worst match locked mu0_s31.json to
5 decimals; recorded _slots field matches locked backlog column bitwise-level).

This script rewrites both fields to their true values under the same keys and adds an
explicit units_repair note. Idempotent via the note's presence.
"""
import json, glob, sys

HERE = "/home/rumanto/simulator/orchestration/causalkd_congestion_loss_test_20261223"
NOTE = ("units_repair 2026-12-23: run_ops returns minutes already (Q=slots*10); original writer "
        "multiplied by 10 again. backlog_mean_slots/p95_*_slots held TRUE minutes and _minutes held 10x; "
        "both rewritten to true minutes/slots. Rollout/utilities unaffected "
        "(seed31 kd_total dutil/harmed/worst == locked mu0_s31.json: +0.00147/15/-0.0651).")

for f in sorted(glob.glob(HERE + "/out/ablation_s*.json")):
    d = json.load(open(f))
    if any("units_repair" in r.get("note", "") for r in d.get("results", []) if isinstance(r, dict) and "note" in r) \
       or d.get("units_repair"):
        print("already repaired:", f); continue
    for r in d["results"]:
        for pre in ("backlog_mean", "p95_site_mean", "p95_worst_site"):
            true_minutes = r[pre + "_slots"]          # recorded _slots field held TRUE minutes
            true_slots = r[pre + "_minutes"] / 10.0    # recorded _minutes field held 10x minutes
            r[pre + "_minutes"] = true_minutes
            r[pre + "_slots"] = true_slots
        r["units_repair_note"] = NOTE
    d["units_repair"] = True
    d["buffer_note"] = "buffer 'rings' field is E=8 (sites); each episode has 48 rings"
    json.dump(d, open(f, "w"))
    print("repaired:", f)
print("done")
