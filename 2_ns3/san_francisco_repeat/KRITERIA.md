# Repeat of the San Francisco part of both ns-3 tests, with heights above the ground
Approved by Yuliadi Rumanto on 27 December 2026, 21:31 WIB (6 CPU cores).

Why: the San Francisco scene has hilly terrain (0 to 104 m), but the gNB was placed at z = 25 m and the users at z = 1.5 m. In the first test all 17 gNBs and 529 of 544 users were below the ground. Found on 27 December 2026 while a figure was drawn, after the results of both tests were known. The old San Francisco results are withdrawn and kept on file. The scenes of Florence, Munich and Etoile have flat ground at z = 0 and are not affected; UMi uses no scene.

What changes, geometry only:
1. gNB 25 m and users 1.5 m above the terrain, the users at every one of the 52 time steps.
2. 44 candidate users are traced; the first 32 that keep at least one path at every step are used.
3. New sites. First test: seeds 301-317, reserve 318-340. Second test: seeds 401-417, reserve 418-440, paired in order with trainings 100-116. None was opened before; site 901 was used for development (timing and completeness only).
4. A separate program (check_site.py) measures the heights again. A site that fails its trace or this check is logged and replaced by the next reserve seed, before any controller runs there. If more than half of the attempts of a test fail, San Francisco is declared unusable.

What does not change: networks, methods, slot price 1.4, tuned OLLA target 7%, 15 dB interference margin, 32 users with half controlled, 2.2 s, 17 seeds, both analysis programs (same files as in the first tests).

First test, 9 methods, hypotheses for a city as before, in order, 95% paired t interval over 17 seeds: H1 CausalKD above OLLA 7%: lower end > 0. H2 not worse than BLER 10% by 0.5 point: lower end > -0.5. H3 above KD from the log: > 0. H4 above own throughput: > 0. H5 equal to no teacher: 90% interval within 1 point.
Second test, 14 methods: descriptive in San Francisco, as before.
"Cities win" needs H1 and H2 in San Francisco and in Florence.

Rules: everything locked by sha256 before the first new trace; the traces are locked before the first controller run. All results are reported whatever their direction and replace the old ones; the paper says that the first San Francisco runs were withdrawn and why. A failed run is repeated with the same seed. No change of method, price or limit after results are seen. Not met = "cannot be concluded" unless the whole interval is below the limit.
