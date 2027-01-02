"""Aggregate per-seed CESNET congestion-loss ablation JSONs -> results.json + cesnet_ablation_summary.csv.

Honest reporting: win/tie/loss per (arm, load) vs baseline_kd is computed on PAIRED same-seed
differences (|d| <= 0.002 utility = tie) and reported as-is; no significance claims (2 seeds only).
Compression-reversal closure at load 3.5 is judged against BOTH the tuned rule (does the arm beat
the rule like the teacher does?) and teacher_total (does the arm close the teacher-student gap?).
"""
import json, glob, csv
import numpy as np

HERE = "/home/rumanto/simulator/orchestration/causalkd_congestion_loss_cesnet_s16rerun_20261224"
ARMS_ORDER = ["rule", "teacher_total_locked", "kd_total_locked", "teacher_own_locked", "kd_own_locked",
              "direct_total_locked", "baseline_kd", "cong_flow_only", "cong_queue_only", "cong_full"]
LOADS = [2.5, 3.0, 3.5]
TIE = 0.002

runs = [json.load(open(f)) for f in sorted(glob.glob(HERE + "/out/ablation_s*.json"))]
runs = [r for r in runs if not r.get("smoke")]
assert runs, "no full per-seed JSONs found"
print("aggregating %d seed runs: %s (smoke excluded)" % (len(runs), [r["seed"] for r in runs]))

rows = []
for r in runs:
    for rec in r["results"]:
        rows.append(dict(seed=r["seed"], load=rec["load"], arm=rec["arm"], **{k: rec[k] for k in (
            "dutil_mean", "dutil_teacher_mean", "harmed", "worst", "util_mean", "rule_score",
            "backlog_mean_slots", "backlog_mean_minutes", "p95_site_mean_slots", "p95_site_mean_minutes",
            "p95_worst_site_slots", "p95_worst_site_minutes", "backlog_all_p95_slots", "fwd")}))

base = {(r["seed"], r["load"]): r for r in rows if r["arm"] == "baseline_kd"}
teach = {(r["seed"], r["load"]): r for r in rows if r["arm"] == "teacher_total_locked"}
kdlock = {(r["seed"], r["load"]): r for r in rows if r["arm"] == "kd_total_locked"}
for r in rows:
    b = base[(r["seed"], r["load"])]
    r["d_dutil_vs_baseline"] = r["dutil_mean"] - b["dutil_mean"]
    r["d_worst_vs_baseline"] = r["worst"] - b["worst"]
    r["d_p95_vs_baseline"] = r["p95_site_mean_minutes"] - b["p95_site_mean_minutes"]
    r["d_dutil_vs_teacher"] = r["dutil_mean"] - teach[(r["seed"], r["load"])]["dutil_mean"]
    r["d_dutil_vs_kdlock"] = r["dutil_mean"] - kdlock[(r["seed"], r["load"])]["dutil_mean"]

f2 = lambda x: round(float(x), 4)
summary = []
for arm in ARMS_ORDER:
    for load in LOADS:
        rs = [r for r in rows if r["arm"] == arm and r["load"] == load]
        if not rs:
            continue
        n = len(rs); e = lambda k: sum(r[k] for r in rs) / n
        row = dict(arm=arm, load=load, n_seeds=n,
                   dutil_mean=f2(e("dutil_mean")), dutil_teacher_mean=f2(e("dutil_teacher_mean")),
                   harmed_sites_mean=f2(e("harmed")), worst_site_mean=f2(e("worst")), util_mean=f2(e("util_mean")),
                   backlog_mean_slots=f2(e("backlog_mean_slots")), backlog_mean_min=f2(e("backlog_mean_minutes")),
                   p95_site_mean_min=f2(e("p95_site_mean_minutes")), p95_worst_site_min=f2(e("p95_worst_site_minutes")),
                   fwd_mean=f2(e("fwd")))
        if arm not in ("rule",):
            dd = [r["d_dutil_vs_baseline"] for r in rs]
            row["paired_d_dutil_vs_baseline"] = f2(sum(dd) / n)
            row["paired_verdict_vs_baseline"] = "win" if all(v > TIE for v in dd) else ("loss" if all(v < -TIE for v in dd) else
                                                   ("tie" if all(abs(v) <= TIE for v in dd) else "mixed(%s)" % ",".join(
                                                       "W" if v > TIE else ("L" if v < -TIE else "T") for v in dd)))
            dt = [r["d_dutil_vs_teacher"] for r in rs]
            row["paired_d_dutil_vs_teacher"] = f2(sum(dt) / n)
            row["gap_closed_vs_teacher"] = "all_seeds" if all(v > -TIE for v in dt) else ("some_seeds" if any(v > -TIE for v in dt) else "no")
        summary.append(row)

# ---- held-out teacher-student gap ----
gaps = {}
for r in runs:
    for arm, g in r["heldout_gap"].items():
        gaps.setdefault(arm, []).append(g)
gap_rows = [dict(arm=a, heldout_kd_loss=f2(np.mean([g["heldout_kd_loss"] for g in gs])),
                 heldout_flow_mse=f2(np.mean([g["heldout_flow_mse"] for g in gs]))) for a, gs in sorted(gaps.items())]

# ---- load-3.5 compression reversal + focal-institution / worst-4-ring analysis ----
rev = {}
for load in LOADS:
    L = {}
    for r in runs:
        kd = next(x for x in r["results"] if x["load"] == load and x["arm"] == "kd_total_locked")
        tt = next(x for x in r["results"] if x["load"] == load and x["arm"] == "teacher_total_locked")
        kd_node, tt_node = np.array(kd["node"]), np.array(tt["node"])
        per_ring_gap = (kd_node - tt_node).mean(1)               # [60] teacher-student gap per ring
        arm_gap = {}
        for arm in ("baseline_kd", "cong_flow_only", "cong_queue_only", "cong_full"):
            ar = next(x for x in r["results"] if x["load"] == load and x["arm"] == arm)
            arm_gap[arm] = dict(vs_rule=f2(ar["dutil_mean"]), vs_teacher=f2(ar["dutil_teacher_mean"]),
                                closes_reversal=bool(ar["dutil_mean"] > 0 and ar["dutil_teacher_mean"] > -TIE))
        w4 = np.argsort(per_ring_gap)[:4]                        # 4 rings with the most negative gap
        L[str(r["seed"])] = dict(
            locked_gap_vs_rule=dict(teacher=f2(tt["dutil_mean"]), kd_total=f2(kd["dutil_mean"]),
                                    compression_reversal=f2(kd["dutil_mean"] - tt["dutil_mean"])),
            arm_gap=arm_gap,
            worst4_rings=[int(i) for i in w4],
            worst4_locked_gap=f2(per_ring_gap[w4].mean()),
        )
    rev["load_%.1f" % load] = L

# focal-institution analysis from the harness's stored focal deltas (per ring, at the ring's focal site)
focal = {}
for load in LOADS:
    F = {}
    for r in runs:
        fa = r["focal_analysis"]["%.1f" % load]
        fd = {k: f2(np.mean(v)) for k, v in fa["focal_delta"].items() if k in ARMS_ORDER}
        F[str(r["seed"])] = dict(focal_delta_mean=fd,
                                 kd_total_minus_teacher_focal=f2(fd["kd_total_locked"] - fd["teacher_total_locked"]))
    focal["load_%.1f" % load] = F

# bootstrap CIs (10000 resamples over the 60 evaluation rings, rng(0), mirroring locked ci.py) at each load
boot = {}
for load in LOADS:
    per = {}
    for arm in ("teacher_total_locked", "kd_total_locked", "baseline_kd", "cong_flow_only", "cong_queue_only", "cong_full"):
        d = np.array([np.array(next(x for x in r["results"] if x["load"] == load and x["arm"] == arm)["node"]).mean(1) for r in runs])  # [seeds,60]
        m = d.mean(0)
        b = np.random.default_rng(0).integers(0, m.shape[0], (10000, m.shape[0]))
        q = np.quantile(m[b].mean(1), (.025, .975))
        per[arm] = dict(mean_vs_rule=f2(m.mean()), ci95=[f2(q[0]), f2(q[1])])
    boot["load_%.1f" % load] = per

anchor = {str(r["seed"]): r["anchor_check"] for r in runs if r.get("anchor_check")}
max_anchor = max((v["abs_diff"] for a in anchor.values() for v in a.values()), default=None)

out = dict(
    label="DEV-ONLY exploratory congestion_distillation_loss 4-arm ablation on CESNET edge (frozen teachers s14/s15/s16, locked eval rings 5679, uncapped cost)",
    seeds=[r["seed"] for r in runs], loads=LOADS,
    queue_limit=dict(slots=1.0, minutes=10.0,
                     formula="step(): last = keep + r_{L(i)} + l_{Rt(i)} + q; q = max(0, last - 1); capacity 1 slot; "
                             "1 slot = 10 minutes (D=144/day); cost c = KAP*q, KAP=0.5, UNCAPPED (2026-12-19 fix)"),
    provenance=dict(checkpoint_sha256={str(r["seed"]): r["checkpoint_sha256"] for r in runs},
                    stage_sha={str(r["seed"]): r["stage_sha"] for r in runs},
                    congestion_loss_sha256=runs[0]["congestion_loss_sha256"],
                    run_ops_equiv_maxdiff=max(r["run_ops_equiv_maxdiff"] for r in runs),
                    anchor_check=anchor, anchor_max_abs_diff=max_anchor,
                    buffer={str(r["seed"]): r["buffer"] for r in runs}, distil_iters=runs[0]["distil_iters"]),
    heldout_gap=gap_rows, summary=summary, compression_reversal=rev, focal_institution=focal, bootstrap_vs_rule=boot)
json.dump(out, open(HERE + "/results.json", "w"), indent=1)

cols = ["arm", "load", "n_seeds", "dutil_mean", "dutil_teacher_mean", "harmed_sites_mean", "worst_site_mean",
        "util_mean", "backlog_mean_slots", "backlog_mean_min", "p95_site_mean_min", "p95_worst_site_min", "fwd_mean",
        "paired_d_dutil_vs_baseline", "paired_verdict_vs_baseline", "paired_d_dutil_vs_teacher", "gap_closed_vs_teacher"]
with open(HERE + "/cesnet_ablation_summary.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore"); w.writeheader()
    for row in summary:
        w.writerow(row)
print("WROTE results.json, cesnet_ablation_summary.csv")
for row in summary:
    print(row)
