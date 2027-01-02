# PREREGISTRATION: does congestion-weighted distillation prevent the CESNET failure?

Status: approved by Yuliadi Rumanto on 24 December 2026, locked by SHA-256 (LOCK.sha256) before any run. The loss was proposed by Ruki Harwahyu (stated in congestion_loss.py).

## Question
Ordinary distillation gave students that fell below the tuned forwarding rule in some runs. Congestion-weighted distillation did not, but that was tested with three seeds on the same traffic that revealed the failure. Does the result hold with new training runs and institutions that were not used in the test?

## Traffic
| Set | Institutions | Role |
|---|---|---|
| A (primary) | the 25 "dev" institutions | Disjoint from the 60 training and 65 test institutions |
| B (secondary) | the 65 test institutions already in the paper | Measures how often the failure recurs; not new traffic |

- Set A was used earlier in development of the edge study, so it is separate from the test set but not untouched. The paper must say so.
- Checked from the arrivals alone, before any controller was run on set A for this test: 3 of the 25 institutions demand more than their own capacity on average at load 3.5 (1.42, 1.10 and 1.05 times). Three of the 65 test institutions do so too (highest 1.64).
- 60 rings of eight sites per set. Ring seed 20261225 for set A; the paper's rings (seed 5679) for set B.
- Rule tuning on days 49-62, evaluation on days 63-272, loads 2.5, 3.0 and 3.5, as in the paper.

## Training runs
Ten new seeds, 20 to 29. Each seed trains new system and own-utility teachers with the paper's settings, then these students (2 x 24 units, 938 parameters):
1. ordinary distillation;
2. congestion-weighted distillation with alpha = 1, w_f = 1, w_q = 1, queue limit 1 slot;
3. own-utility student.

Students 1 and 2 share the initialization and minibatches within a seed. Unlike the earlier test, the initialization changes from seed to seed (20270000 + seed). The weights are not tuned.

## Criteria (set A, load 3.5)
| | Criterion | Met if |
|---|---|---|
| H1 (primary) | Congestion-weighted minus ordinary, mean utility | 95% interval above 0 |
| H2 | Congestion-weighted minus rule, mean utility | 95% interval above 0 |
| H3 | Congestion-weighted students above the rule | at least 9 of 10 seeds |
| H4 | Harmed sites (loss > 0.002), congestion-weighted minus ordinary | 95% interval below 0 |

Intervals: 10,000 bootstrap draws that resample seeds, then rings. "Rule" is the better of the global and per-ring tuned rule on the evaluation days, as in the paper.

## Also reported, whatever the outcome
- Number of ordinary students below the rule out of 10, with an exact 95% binomial interval, on sets A and B.
- The same four comparisons at loads 2.5 and 3.0, and on set B.
- H1 again after leaving out each overloaded institution in turn.
- Comparison with the own-utility student.
- The student from the paper's original minibatch sampler, for reference.
- Every seed, including failed or unstable ones.

## How the result will be used
| Outcome | Consequence for the paper |
|---|---|
| H1 and H2 met | The loss becomes a confirmed contribution |
| H1 met, H2 not met | Better than ordinary distillation, but not shown to beat the rule; say both |
| H1 interval below 0 | Report as harmful; remove the loss from the contributions |
| H1 not met because ordinary distillation rarely fails on set A (at most 1 of 10 seeds below the rule) | Inconclusive; say that the failure was specific to the first institution |
| H1 not met although ordinary distillation fails | Report as a negative result; remove the loss from the contributions |

## Limits known in advance
- Ten seeds give a wide interval for the failure rate: 3 failures in 10 is compatible with roughly 7% to 65%.
- Rings share institutions, so 60 rings are not 60 independent cases, least of all in set A with 25 institutions.
- This is simulation with measured arrivals; queues and forwarding are modeled.

## Changes from the draft the author approved
Made before locking, without seeing any result: the initialization formula, the definition of "rarely", the two extra outcome rows, and the reference student. Criteria, traffic, seeds and weights are unchanged.

## Rules
No early stopping, no added seeds, no change of weights. A crash is rerun with the same seed and recorded. Code is checked first by reproducing seed 14 of the earlier run exactly; otherwise the run stops. The analysis was tested on synthetic data before locking.

This is a copy for reading. It differs from the locked file `PREREG.md` (SHA-256 19818b05f582e18e0c0cc381427e18d503c54db85559249b007302aff828333c) only in the status line; the authors keep the original.
