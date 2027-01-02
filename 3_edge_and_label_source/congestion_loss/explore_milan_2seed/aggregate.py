"""Aggregate per-seed ablation JSONs -> results JSON + ablation_summary.csv (DEV-ONLY).

Honest reporting: win/tie/loss per (arm, load) vs baseline_kd is computed on paired
same-seed differences and reported as-is; no significance claims (2 seeds only).
"""
import json, glob, csv, os, sys

HERE = "/home/rumanto/simulator/orchestration/causalkd_congestion_loss_test_20261223"
ARMS_ORDER = ["rule", "kd_total_locked", "kd_own_locked", "direct_total_locked",
              "baseline_kd", "cong_flow_only", "cong_queue_only", "cong_full"]
LOADS = [1.6, 1.7, 1.8]

files = sorted(glob.glob(HERE + "/out/ablation_s*.json"))
assert files, "no per-seed JSONs found"
runs = [json.load(open(f)) for f in files]
print("aggregating %d seed runs: %s" % (len(runs), [r["seed"] for r in runs]))

# flat rows: one per (seed, load, arm)
rows = []
for r in runs:
    for rec in r["results"]:
        rows.append(dict(seed=r["seed"], load=rec["load"], arm=rec["arm"],
                         dutil_mean=rec["dutil_mean"], harmed=rec["harmed"], worst=rec["worst"],
                         util_mean=rec["util_mean"],
                         backlog_mean_minutes=rec["backlog_mean_minutes"],
                         p95_site_mean_minutes=rec["p95_site_mean_minutes"],
                         p95_worst_site_minutes=rec["p95_worst_site_minutes"], fwd=rec["fwd"]))

# paired deltas vs baseline_kd (same seed, same load)
base = {(r["seed"], r["load"]): r for r in rows if r["arm"] == "baseline_kd"}
for r in rows:
    b = base[(r["seed"], r["load"])]
    r["d_dutil_vs_baseline"] = r["dutil_mean"] - b["dutil_mean"]
    r["d_worst_vs_baseline"] = r["worst"] - b["worst"]
    r["d_p95_vs_baseline"] = r["p95_site_mean_minutes"] - b["p95_site_mean_minutes"]

def f2(x): return round(x, 4)

# per (arm, load) mean over seeds + paired verdict vs baseline_kd
summary = []
for arm in ARMS_ORDER:
    for load in LOADS:
        rs = [r for r in rows if r["arm"] == arm and r["load"] == load]
        if not rs:
            continue
        n = len(rs)
        e = lambda k: sum(r[k] for r in rs) / n
        row = dict(arm=arm, load=load, n_seeds=n,
                   dutil_mean=f2(e("dutil_mean")), harmed_sites_mean=f2(e("harmed")),
                   worst_site_mean=f2(e("worst")), util_mean=f2(e("util_mean")),
                   backlog_mean_min=f2(e("backlog_mean_minutes")),
                   p95_site_mean_min=f2(e("p95_site_mean_minutes")),
                   p95_worst_site_min=f2(e("p95_worst_site_minutes")), fwd_mean=f2(e("fwd")))
        if arm not in ("rule", "baseline_kd"):
            dd = [r["d_dutil_vs_baseline"] for r in rs]
            row["paired_d_dutil_mean"] = f2(sum(dd) / n)
            wins = sum(1 for v in dd if v > 0.002); losses = sum(1 for v in dd if v < -0.002)
            row["paired_verdict"] = "win" if wins == n else ("loss" if losses == n else "mixed")
            dw = [r["d_worst_vs_baseline"] for r in rs]
            row["paired_d_worst_mean"] = f2(sum(dw) / n)
            dp = [r["d_p95_vs_baseline"] for r in rs]
            row["paired_d_p95_mean"] = f2(sum(dp) / n)
        summary.append(row)

# held-out teacher-student gap per arm (mean over seeds)
gaps = {}
for r in runs:
    for arm, g in r["heldout_gap"].items():
        gaps.setdefault(arm, []).append(g)
gap_rows = [dict(arm=a, heldout_kd_loss=f2(sum(g["heldout_kd_loss"] for g in gs) / len(gs)),
                 heldout_flow_mse=sum(g["heldout_flow_mse"] for g in gs) / len(gs))
            for a, gs in sorted(gaps.items())]

out = dict(label="DEV-ONLY exploratory congestion_distillation_loss 4-arm ablation (Milan/edge, MU=0, locked stage)",
           seeds=[r["seed"] for r in runs], loads=LOADS,
           queue_limit=dict(slots=1.0, minutes=10.0,
                            formula="queue_limit = 1.0 slot; slot = one 10-minute slot of site service capacity; "
                                    "step(): q_after = max(0, keep + r_{L(i)} + l_{Rt(i)} + q - 1), capacity = 1 slot"),
           per_seed_meta=[dict(seed=r["seed"], wall_seconds=r["wall_seconds"], teacher_val_total=r["teacher_val_total"],
                               buffer=r["buffer"], distil_iters=r["distil_iters"]) for r in runs],
           heldout_gap=gap_rows, summary=summary)
json.dump(out, open(HERE + "/results.json", "w"), indent=1)

cols = ["arm", "load", "n_seeds", "dutil_mean", "harmed_sites_mean", "worst_site_mean", "util_mean",
        "backlog_mean_min", "p95_site_mean_min", "p95_worst_site_min", "fwd_mean",
        "paired_d_dutil_mean", "paired_d_worst_mean", "paired_d_p95_mean", "paired_verdict"]
with open(HERE + "/ablation_summary.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
    w.writeheader()
    for row in summary:
        w.writerow(row)
print("WROTE results.json, ablation_summary.csv")
for row in summary:
    print(row)
