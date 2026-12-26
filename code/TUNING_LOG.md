# Tuning log (inner split only: train folds 2-4, validate fold 1; fold 0 never used)
All runs in this log used the original candidate list (candidates.csv); see amendment 7 of the protocol.
Stage 1, 10 % labels = 53 scans, draw 0. CPM on fold 1.
| steps | rate | CPM | AUC | AP |
|---|---|---|---|---|
| 1000 | 0.001 | 0.410 | 0.912 | 0.313 |
| 1000 | 0.003 | 0.602 | 0.952 | 0.547 |
| 1000 | 0.01 | 0.703 | 0.973 | 0.664 |
| 1000 | 0.03 | 0.628 | 0.954 | 0.574 |
| 2000 | 0.003 | 0.677 | 0.973 | 0.628 |
- 2000 steps at 0.03 was started and stopped after 1 minute, before any result: 0.03 was already worse than 0.01 at 1000 steps, and the core was needed.
- Reduced precision (bfloat16) and torch.compile were timed and rejected: 3.3x and 2.2x slower for this network, and both changed the gradients.
- Exploratory stage-2 trial p2x_lr0.003 uses the 1000-step stage-1 network; it is a check for faults, not the tuning run.
| 2000 (all labels, 533 scans) | 0.01 | 0.753 | 0.991 | 0.785 |
- 14:46 UTC. Frozen for the full-label networks: 4000 steps at 0.01 (the best rate of the grid; twice the stage-1 steps because there are ten times as many labels). The same budget is used for the wider and the standard-convolution networks. No test fold was looked at.
| 2000 | 0.01 | 0.767 | 0.978 | 0.733 |
- 14:48 UTC. With 10 % labels, 2000 steps beat 1000 steps by 0.064 CPM, and also beat 2000 steps with all labels (0.753). So training length, not labels, was the limit at this budget. Before freezing: test 4000 steps at 10 %, and the supervised result with 2.5 % and 5 % labels.
- Exploratory p2x (from the 1000-step network, rate 0.003, 600 steps): supervised 0.709 from 0.703.
- 14:53 UTC, before any Mean Teacher or FixMatch run on real CT: unlabelled cubes per labelled cube set to 1 (was 2), so that every method trains on exactly 64 cubes per step and the budgets are equal.
- p2x (exploratory, 1000-step network, stage-2 rate 0.003): supervised 0.709, prevalence-matched 0.703. Stopped before balanced top-K finished; it only checked for faults.
- Noise of one pilot comparison (paired bootstrap over the patients of fold 1): 95 % interval about +-0.03 CPM. 1000 vs 2000 steps at 10 % labels: -0.064 [-0.091, -0.032]. All labels vs 10 % labels, both 2000 steps: -0.014 [-0.050, +0.019].
- Started and stopped before any result, to free cores: 500 steps at 0.003 (10 % labels) and 2000 steps at 0.003 (all labels).
| 2000 (2.5 %, 13 scans) | 0.01 | 0.633 | 0.930 | 0.577 |
| 2000 (5 %, 27 scans) | 0.01 | 0.653 | 0.966 | 0.600 |
- 15:29 UTC. Rule b of amendment 3 gives 5 % as the main share: at 5 % the supervised network lies 0.114 below the best pilot network (0.767). The 4000-step pilot, still running, cannot change this: it can only raise the best value, and 10 % at the longer stage 1 would then be that best value itself.
| 4000 (10 %, 53 scans) | 0.01 | 0.770 | 0.972 | 0.754 |
- 15:46 UTC. Rule a: +0.003 CPM for twice the steps, below the limit of 0.03, so stage 1 keeps 2000 steps. The stage-1 runs of the main share were queued.

Stage 2, 10 % labels, from the same 2000-step stage-1 network (CPM 0.767 on fold 1), 600 steps. True labels (oracle) are listed for reference and do not count for rule c.
| method | rate | CPM | AUC | AP |
|---|---|---|---|---|
| supervised | 0.003 | 0.757 | 0.976 | 0.721 |
| pl_balanced | 0.003 | 0.769 | 0.980 | 0.745 |
| pl_prevalence | 0.003 | 0.753 | 0.977 | 0.721 |
| mean_teacher | 0.003 | 0.748 | 0.976 | 0.717 |
| fixmatch | 0.003 | 0.764 | 0.976 | 0.720 |
| oracle | 0.003 | 0.766 | 0.990 | 0.766 |
| supervised | 0.01 | 0.755 | 0.979 | 0.724 |
| pl_balanced | 0.01 | 0.761 | 0.979 | 0.736 |
| pl_prevalence | 0.01 | 0.745 | 0.975 | 0.708 |
| mean_teacher | 0.01 | 0.732 | 0.974 | 0.698 |
| fixmatch | 0.01 | 0.751 | 0.975 | 0.707 |
| oracle | 0.01 | 0.764 | 0.992 | 0.765 |
- 16:20 UTC. Rule c: mean CPM over the five methods 0.749 at rate 0.01 and 0.758 at rate 0.003, so stage 2 uses 0.003. All stage-2 parts of the study were queued.
- The spread between the methods in this table is within the noise of one pilot fold (about +-0.03 CPM); it is not a result.
