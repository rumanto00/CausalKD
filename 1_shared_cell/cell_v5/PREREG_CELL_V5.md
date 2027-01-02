# Shared cell, history-aware CausalKD: plan fixed before seeds 51-60
Design was chosen on development seeds 1, 2, 3 (dev1.py, dev2.py). Seeds 51-60 have not been used before. 100 cells per seed and condition.
Student (ckd): 32+32 hidden units, inputs = last report, its age, running mean of the user's reports, number of reports, estimated channel memory, slot price. MSE on teacher scores at random prices.
Baselines: OLLA 10% (reference); OLLA with target tuned per condition (tuned); a predictor with the same inputs as CausalKD that sends the fastest MCS with predicted first-attempt error <= 10% or 15% (bler10, bler15), using the 128+128 network;
own = same student trained to maximize the user's own expected bits / expected attempts; last = same student that sees only the last report and its age.
Intervals: 95% percentile bootstrap, 5000 draws, resampling seeds and then cells; harmed = share of OLLA users losing more than 1%, same resampling.
Criteria (each met only if every listed interval excludes zero; gain = change of cell throughput relative to all-OLLA)
V1 ckd > tuned, bler10 and bler15 in gain at U = 8, 16, 32.
V2 ckd > own in gain at U = 16, 32, and at U = 32 with all users on the student.
V3 ckd harms fewer users than own at U = 8, 16, 32.
V4 ckd at price 1.2 has higher gain and fewer harmed users than bler15 at U = 16, 32.
V5 ckd > last in gain at U = 8, 16, 32.
V6 ckd keeps at least 90% of its teacher's gain at U = 32 (lower limit of the ratio above 0.9).
Expected against us: own > ckd at U = 4, because no other user waits and the right price is the user's own rate.
Reported without a criterion: all other conditions, price sweep, student-user and OLLA-user gains.
