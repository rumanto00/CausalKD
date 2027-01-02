# First two rows of Table S1

Two tests of an earlier cell study, kept because each has a criterion that was not met. No other table or figure uses them. The own-throughput teacher in these files scores an MCS by E[B/N]; the paper uses E[B]/E[N] (Section S2 of the supplement).

- **Tuned PPO** (`test_c2`): the lead over PPO with a system reward at 60k packets was not established. `python ci_c2.py test_c2`
- **Penalty** (`test_safe`): with the penalty, the gain over all-OLLA was lost. `python ci_cell2.py test_safe/n11.json test_safe/n12.json test_safe/n13.json`
