# Study protocol (written 25 Dec 2026, before any training run on real CT)

## Question
With labels for only a few CT scans, does pseudo-labelling improve a 13,000-parameter 3D CNN for lung nodule false-positive reduction on real CT, and what decides whether it helps?
Background: the conference paper (LiteNoduleNet3D) tested balanced top-K pseudo-labels only on synthetic volumes, with a test set that was half nodules (75 of 150). In LUNA16, 1 candidate in 408 is a nodule.

## Data
LUNA16: 888 CT scans of 887 patients from LIDC-IDRI, 551,065 candidate locations (official V1 list), 1,186 reference nodules. Cubes 32x32x32 at 1 mm, HU -1000..400.
Five folds from pairs of official LUNA16 subsets, split by patient. 1,120 of 1,186 nodules have a candidate, so sensitivity cannot exceed 0.944.
The unlabelled pool is every candidate of the unlabelled training scans. Labels are never used to shape it.

## Conditions
Labels are given per scan: 5 %, 10 % (main) or 20 % of the training scans, nested, new random draw per fold and draw index. All methods of a run share the same stage-1 network.
- stage1: supervised training on the labelled scans.
- supervised: stage 2 with labelled data only (control for the extra steps). REFERENCE for all comparisons.
- pl_balanced: conference method. K most confident nodules and K most confident non-nodules, once. K = expected number of nodules in the pool, from the labelled scans' nodule rate.
- pl_threshold: pseudo-nodule if p >= 0.9, pseudo-non-nodule if p <= 0.1.
- pl_prevalence (proposed): top half of the expected nodule count as pseudo-nodules; random candidates below the top 3x expected count as pseudo-non-nodules; the band between is left out.
- mean_teacher, fixmatch: consistency methods on the same pool.
All stage-2 runs: same start weights, steps, learning rate, batch size and augmentation.
Full-label reference: the same network with all training labels; also widths x2 and x4 and a standard-convolution twin if time allows.

## Tuning
Only on an inner split of fold 0's training data (train on folds 2-4, validate on fold 1): iterations and learning rates, chosen by the mean CPM over methods, then frozen for all folds. Fold 0 is never touched by tuning and is also reported on its own.

## Outcomes and statistics
Primary: CPM (mean sensitivity at 1/8, 1/4, 1/2, 1, 2, 4, 8 false positives per scan, official LUNA16 rules) on pooled out-of-fold predictions over all candidates.
Primary comparisons at 10 % labels: each of the five stage-2 methods against `supervised`. Paired bootstrap over patients (2,000 resamples), 95 % percentile CI, two-sided p from the bootstrap, Holm correction over the five.
Support: the paired per-run differences (5 folds x draws) and a Wilcoxon signed-rank test on them. Secondary: 5 % and 20 %, AUC, average precision, per-fold CPM.
A null or negative result is reported as such.

## Why it helps or hurts (diagnostics, true labels used only here)
Precision and recall of the pseudo-nodules; nodules hidden among the pseudo-non-nodules. Ablations at 10 %: a 2x2 of pseudo-nodule count (0.5x or 1x the expected count) by pseudo-non-nodule choice (most confident, or random below the band), which contains both pl_balanced (1x, most confident) and pl_prevalence (0.5x, random); then pl_balanced with K x2 and x4.
Ceiling: `oracle`, the same stage 2 with the pool's true labels. It is not a method; it bounds what any pseudo-label choice could gain with this training budget.

## Explanation audit
One candidate per nodule with a radiologist mask, always explained by the model that did not train on that scan. Grad-CAM, SHAP (expected gradients), integrated gradients, occlusion.
Scores: share of explanation inside the radiologist mask against the mask's share of the volume; pointing game. Controls: centred Gaussian, raw intensity, random-weight network. Test with the nodule shifted 6-8 voxels off centre. Compare full-label and 10 %-label models.

## Efficiency
Parameters, multiply-accumulate operations and single-thread CPU latency for every architecture, on one machine.

## Subgroups (descriptive, no tests)
Nodule diameter, texture, subtlety, scanner vendor, slice thickness.

# Amendments (all times UTC, 25 Dec 2026; none of them used a result from a test fold)
1. 14:46. The full-label networks train for 4000 steps, twice the stage-1 length, because they have many times more labels.
2. 14:53. Every method trains on 64 cubes per step (one unlabelled cube per labelled cube, 32 + 32), so that no method gets a larger budget.
3. 15:05, before the pilots with 2.5 % and 5 % labels and the 4000-step pilot had finished. Reason: on the inner split, 53 labelled scans (10 %) gave the same CPM as 533 (0.767 and 0.753, both 2000 steps), so at 10 % there may be nothing left for unlabelled scans to add. The label shares become 2.5 %, 5 % and 10 % instead of 5 %, 10 % and 20 %. Rules, fixed now, using supervised pilot networks only:
   a. Stage 1 keeps 2000 steps unless 4000 steps gain more than 0.03 CPM (the paired noise of one pilot fold).
   b. The main share is the largest of the three at which the supervised network lies at least 0.05 CPM below the best supervised pilot network. If none does, it is 2.5 %. The other two are the side shares (one draw per fold).
   c. Stage-2 learning rate: the one (0.01 or 0.003) with the higher mean CPM over all stage-2 methods, the supervised reference included. Stage 2 lasts 600 steps.
4. 15:05. The accepted pseudo-nodules are described in four groups instead of two, with the official LUNA16 lists: reference nodule (three or four radiologists), outlined as a nodule of 3 mm or more by one or two radiologists only, other finding on the ignore list, none of these. Description only; no method sees it.
5. 15:05. Explanation audit: the pointing score takes, for a map with tied maxima (occlusion blocks), the tied voxel nearest the centre of the tied block. Networks: all labels; main share, supervised; random weights.
6. 15:05. Scoring runs in OpenVINO (float32) instead of PyTorch for speed. The two engines differ by at most 1.2e-6 in probability on 13,000 real candidates, and every scoring call checks 64 candidates against the trained PyTorch network.
7. 15:18. Candidate list. The study started on the original LUNA16 list (candidates.csv, 551,065 candidates, 1,120 of 1,186 nodules covered). The challenge page says that this file "should not be used" and names the extended list (candidates_V2.csv) instead. All main runs therefore use the extended list: 754,975 candidates, 1,557 on a nodule (1 in 485), 1,166 of 1,186 nodules covered (ceiling 0.983). Five public copies of the file were compared and are identical. The counts match the challenge page (1,166 of 1,186 nodules). No result of any test fold existed at the time of the switch; the two full-label runs in progress were stopped and never scored. Folds, labels, networks, methods and statistics stay as they are. The pilots on the inner split used the original list, and the settings they gave are kept.
8. 15:32. Explanation audit: if a nodule has several candidates, the one nearest the centre of the radiologists' mask is explained. The script was meant to do this but sorted by the wrong column; corrected before any audit run.
9. 15:33. Order of looking at results: stage-1 and full-label scores may be looked at as they finish (needed to spot faults). Scores of stage-2 methods on test folds are read only through analyse.py, once all runs of the main share exist.
10. 15:30. Outcome of rule b: the main share is 5 % (supervised pilot 0.653, best pilot 0.767); side shares 2.5 % and 10 %.
11. 15:46. Outcome of rule a: 4000 instead of 2000 stage-1 steps changed the CPM by +0.003 (0.770 against 0.767), so stage 1 keeps 2000 steps.
12. 16:03. Training code: two C++ kernels (train_kernels/) replace PyTorch's CPU code for batch norm + ReLU and for the gradient of the depthwise convolutions. The formulas are the same. Reason: a training step takes 0.24 s instead of 0.50 s. On real cubes the kernels' gradients are 5 to 90 times closer to double precision than PyTorch's (test_network.py), because PyTorch adds up to 2 million values in single precision there. All main runs use them. The two full-label runs under way were stopped unfinished and unscored, and restarted. The tuning runs used PyTorch's own code.
13. 16:20. Outcome of rule c: mean CPM over the five stage-2 methods 0.758 at rate 0.003 and 0.749 at rate 0.01 on the inner split, so stage 2 uses 0.003 (600 steps).
14. 17:06. Scoring: LiteNoduleNet3D is scored by a C++ routine (train_kernels/score.cpp) instead of OpenVINO, about 1.5 times faster. On 3,000 real cubes and three networks its probabilities differ from double precision by at most 1.8e-6, like PyTorch's own (1.4e-6); every scoring call still checks 64 candidates against the trained PyTorch network. The first four full-label networks (folds 0 to 3) were scored with OpenVINO.
15. 17:06. The machine was restarted at about 16:37, and the four runs under way were lost. They were started again from the beginning with the same seeds. No finished run was affected.
16. 17:15. Data loading: cubes are requested from the disk a batch ahead. The random draws keep their order; losses, weights and scores of short runs (supervised, balanced top-K, FixMatch) are bit-identical to the version before. No effect on results.
17. 17:24. Training code: a third C++ kernel (train_kernels/first_block.cpp) computes the first convolution, its batch norm and ReLU, and the first depthwise convolution in one go. Same formulas. The gradients of the whole network on real cubes differ from double precision by 5e-7 to 5e-4 (PyTorch's own by 1e-2 to 5e-2). The teacher network of Mean Teacher and FixMatch is computed by the scoring routine (largest difference to PyTorch 9e-8). All runs that start after 17:24 use it; the five full-label networks and the first three stage-1 networks (draw 0, folds 0 to 2) use the two separate kernels of amendment 12. All stage-2 runs of the study use the new version, so every comparison between methods is made with identical code.
18. 17:25, before any audit run. The occlusion maps of LiteNoduleNet3D (512 forward passes per map) are computed with the C++ scoring routine instead of PyTorch. On three nodules the maps differ by at most 2e-6 of their maximum and have the same peak voxel; all other maps are computed as before.
19. 18:46. All runs of the main comparison were finished, so `analyse.py` was run on them for the first time (rule 9). The ablation, audit, other label shares and standard-convolution runs were still queued or running. Their settings had been frozen before and were not changed after this look.
20. 20:47. Ablation, audit, and the 2.5% and 10% label shares were finished, so their planned analysis was run. Only the standard-convolution network was still training. No setting was changed after this look.
21. 21:34. The standard-convolution network and the speed measurement finished, and the whole analysis was run again on all 75 runs. No earlier number changed through this.
