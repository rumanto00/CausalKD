# CONGESTION_LOSS_RECORD — DEV-ONLY exploratory ablation (2026-12-23)

**Status: exploratory, not preregistered, two seeds, no significance testing. Comparisons are paired and descriptive.**

## Objective

Test the `congestion_distillation_loss` proposed by Ruki Harwahyu on the Milan edge pipeline (MU=0), as an additive term during student distillation:

```python
error         = student_flows - teacher_flows.detach()
weighted_flow = (1 + alpha * queue_before.unsqueeze(-2)) * error.square()
flow_term     = weighted_flow.sum(dim=-1).mean()
queue_term    = torch.relu(queue_after - queue_limit).square().mean()
total         = kd_loss + flow_weight * flow_term + queue_weight * queue_term
```

Implemented **verbatim** in `congestion_loss.py` (sha256 `00c8d607…f733`). The locked `kd_loss` formula
(`(a·((o0−y0)² + y0·(o1−y1)²)).mean()`) is unchanged in all arms; congestion terms are additive.

## Isolation and provenance

- The training/eval chain execs the stage copies **exactly as `mec_fix.py` does** (same patches, cut
  before the eval loop), so the locked students `P = {teacher_total, kd_total, kd_own, direct_total}`
  are trained unmodified in-memory and evaluated by `run_ops` extracted **verbatim** from
  `stage/mec_fix.py` (uncapped cost model, `c = KAP·q`).

## Design (paired)

One process per seed (31, 32): exec locked chain → collect ONE ring-level teacher buffer (60 teacher
rollouts × 48 rings, kept steps every 4th, per kept step: features `x[n,8,11]`, `queue_before[n,8]`,
teacher outputs and left/right forwarding, all detached) → train four `Net((24,24))` students with
**identical init, identical window minibatches (8 windows × 8 consecutive kept steps → B=384, H=8, V=8),
identical Adam 2e-3/cosine-6000**; only the loss differs:

| arm | alpha | flow_weight | queue_weight |
|---|---|---|---|
| baseline_kd | – | 0 | 0 |
| cong_flow_only | 1.0 | 1.0 | 0.0 |
| cong_queue_only | 0.0 | 0.0 | 1.0 |
| cong_full | 1.0 | 1.0 | 1.0 |

Flows `[B,H,V,V]`: diagonal = retained work `keep = a − l − r`; off-diagonal only the ring's left/right
neighbour entries (all other entries exactly 0 in both student and teacher). `queue_after` is produced
by a **differentiable one-step ring simulator** on student flows (`last = keep + r_{L(i)} + l_{Rt(i)} +
q_before`, `q_after = (last−1)⁺`); teacher targets detached.

**queue_limit = 1.0 slot = 10.0 minutes of site capacity.** Exact formula/units: in `mec.py`'s model,
queue `q` is in units of one 10-minute slot of site service capacity; the capacity constraint in
`step()` is `q_after = max(0, keep + r_{L(i)} + l_{Rt(i)} + q − 1)` — i.e. a site serves exactly 1 slot
per 10-minute slot. Backlog exceeding 1 slot (= 10 min) is exactly the excess-congestion tail; at the
eval loads the empirical tail confirms this is the active regime (locked `kd_total`: mean backlog
0.08/0.31/1.15 min and worst-site p95 ~90/476/940 min at loads 1.6/1.7/1.8).

## Task 1 — unit verification (all PASS, `logs/unit_test_output.txt`)

Shapes `[B,H,V,V]`/`[B,H,V]`, scalar terms; **zero-weight control bitwise** (`flow_weight=queue_weight=0`
⇒ `total == kd_loss` exactly, including through the queue path); gradients finite/nonzero to
`student_flows` and through the differentiable one-step `queue_after`; **no gradient to detached
teacher**; ring flow-matrix decomposition exactly reproduces the stage `step()` queue (`max|d| = 0`) and
`unsqueeze(-2)` verified to weight destination columns per spec.

## External anchor 

The re-distilled `baseline_kd` and the in-exec locked `kd_total` agree to ≤0.001 d-util / ≤1 harmed site
at every load, and both match the **locked** `test_fix/mu0_s31.json` `kd_total` row exactly
(d-util `+0.00147`, harmed 15, worst `−0.0651` at load 1.6; `stage_verify` reproduction is bitwise equal
to the locked file). The eval reproduces the locked pipeline; results below are comparable to the
locked Major-2b baseline behavior.

**Bookkeeping repair (disclosed):** the per-seed JSONs originally carried a 10× unit error in the
backlog/p95 fields (`run_ops` already returns minutes; the writer multiplied again). Rollouts, utilities
and all delta metrics were unaffected. `repair_units.py` rewrote both seeds' fields to true
minutes/slots with an in-file note; the repair is verified against the locked backlog column
(0.075 min kd_total@1.6, rule 0.123 min — matches `test_fix/mu0_s31.json`).

## Results (2 seeds × 3 loads; paired Δ vs `baseline_kd`, mean over seeds; per-seed signs agree in every cell)

Eval: 100 test rings, days 42–61, `run_ops` verbatim, reference = best-of-rule as in `mec_fix`.
Harm threshold d < −0.002 (mec_fix convention). Backlog in minutes of site capacity.

### Mean Δ-utility (vs reference rule) and paired cost

| arm | 1.6 | 1.7 | 1.8 |
|---|---|---|---|
| baseline_kd | +0.0015 | +0.0055 | +0.0135 |
| cong_flow_only | +0.0014 (Δ −0.0001) | +0.0053 (−0.0002) | +0.0130 (−0.0005) |
| cong_queue_only | +0.0013 (−0.0002) | +0.0048 (−0.0007) | +0.0110 (−0.0025) **loss** (both seeds < −0.002) |
| cong_full | +0.0014 (−0.0001) | +0.0051 (−0.0004) | +0.0123 (−0.0012) |

### Worst-site Δ-utility (higher = better)

| arm | 1.6 | 1.7 | 1.8 |
|---|---|---|---|
| baseline_kd | −0.062 | −0.147 | −0.337 |
| cong_flow_only | −0.062 (Δ −0.000) | −0.143 (+0.005) | −0.323 (+0.014) |
| cong_queue_only | −0.015 (**+0.048**) | −0.045 (**+0.103**) | −0.078 (**+0.259**) |
| cong_full | −0.031 (**+0.031**) | −0.077 (**+0.071**) | −0.157 (**+0.180**) |

### Harmed sites (mean count of d < −0.002, out of 800 site-rings per seed)

| arm | 1.6 | 1.7 | 1.8 |
|---|---|---|---|
| baseline_kd | 17.0 | 39.0 | 87.0 |
| cong_flow_only | 17.0 (0) | 40.0 (+1) | 88.5 (+1.5) |
| cong_queue_only | 24.5 (+7.5) | 43.5 (+4.5) | 82.5 (−4.5) |
| cong_full | 14.5 (−2.5) | 31.5 (−7.5) | 63.5 (**−23.5**) |

### Worst-site p95 backlog (minutes; lower = better)

| arm | 1.6 | 1.7 | 1.8 |
|---|---|---|---|
| baseline_kd | 9.35 | 44.44 | 95.43 |
| cong_flow_only | 9.77 (+0.4) | 43.61 (−0.8) | 93.77 (−1.7) |
| cong_queue_only | 8.88 (−0.5) | 26.19 (**−18.2**) | 59.60 (**−35.8**) |
| cong_full | 9.08 (−0.3) | 34.42 (**−10.0**) | 75.12 (**−20.3**) |

Mean backlog and site-mean p95 are essentially unchanged everywhere (|Δ| ≤ 0.02 min and ≤ 0.06 min) —
the penalty acts on the tail, not the average.

### Held-out teacher–student gap (episodes held out of all arms' training)

| arm | held-out kd_loss (s31 / s32) | flow MSE (s31 / s32) |
|---|---|---|
| baseline_kd | 1.6e-4 / 0.99e-4 | 6.9e-4 / 8.7e-4 |
| cong_flow_only | 3.1e-4 / 1.5e-4 | 2.1e-3 / 1.7e-3 |
| cong_full | 4.1e-3 / 1.2e-3 | 4.5e-3 / 5.3e-3 |
| cong_queue_only | 4.3e-2 / 1.5e-2 | 2.8e-2 / 1.3e-2 |

## Reading (descriptive)

- **cong_full: TIE on mean utility** (Δ −0.0001/−0.0004/−0.0012 at 1.6/1.7/1.8), **WIN on every tail
  metric at every load** (worst-site +0.031/+0.071/+0.180; harmed −2.5/−7.5/−23.5; worst-site p95
  −0.3/−10.0/−20.3 min), with both seeds agreeing in direction in every cell.
- **cong_queue_only: strongest tail wins** (worst-site +0.259 and worst-p95 −35.8 min at 1.8) but a
  **consistent small mean-utility LOSS at 1.8** (−0.0025, both seeds) and +4.5..+7.5 harmed sites at
  1.6/1.7 — it pays a large teacher-fidelity price (held-out kd_loss ~100–270× baseline).
- **cong_flow_only: TIE / nearly inert** — the queue-weighted flow term alone barely moves the student
  (flows are already well matched; extra held-out MSE ≤ 3× baseline), with tiny consistent mean-utility
  cost and marginal tail effects in the same direction as the queue term.
- **The queue-limit penalty is the active ingredient**; at this prototype weighting the flow term's
  interaction is benign (cong_full keeps the queue_term's tail wins while avoiding queue_only's harmed
  count increase at 1.6/1.7).

## Limitations (explicit)

2 seeds, 100 test rings, one scenario (Milan), MU=0 teachers only, prototype hyperparameters
(alpha=1, fw=1, qw=1, limit=1 slot) as specified; no tuning was done. No confidence intervals; paired signs are agreement, not significance. `H=8` windows index
consecutive buffer captures 4 simulator-steps apart (the loss is per-step, so H shapes the batch, not a
rolled-out horizon). Buffer `rings` meta field in per-seed JSONs is a mislabel for E=8 (48 rings per
episode). No preregistration and no test-seed claims.

Checksums: `logs/artifact_hashes.txt`.
