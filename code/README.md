# Pseudo-labels for a small lung-nodule network on LUNA16: code and results

Everything in the paper can be rebuilt from this folder and public data. `$S` below is a working folder of your choice; copy this folder to `$S/work`.

## Data (all public)
| File in `$S/lists` | Source | SHA-256 (first 16) |
|---|---|---|
| candidates_V2.csv | LUNA16 challenge, extended candidate list (754,975 rows); five public copies compared, all identical | 8c168d9113f97a3c |
| annotations.csv | LUNA16 challenge, 1,186 reference nodules | 5ac2d735e7717b0a |
| annotations_excluded.csv | LUNA16 evaluation script package, ignore list | 73a5c139257294fe |
| folds/ | official subsets as published in MONAI-extra-test-data 0.8.1 | |
| luna_series.csv | NCI Imaging Data Commons index (idc-index-data 26.0.0), one row per scan | |
| pylidc_db/ | annotation database of pylidc 0.2.3 | |

The three challenge files were taken from public mirrors. The extended list reproduces the published counts: 754,975 candidates, 1,166 of the 1,186 nodules covered. Compare the checksums with your own download from https://luna16.grand-challenge.org before submission.
CT scans: LIDC-IDRI, bucket `idc-open-data`, licence CC BY 3.0. `run_build.py` streams them; nothing is kept but the cubes (about 36 GB).

## Steps
1. `make_tables.py $S` then `run_build.py $S <shard> 4` for shards 0-3: candidate table, folds, cubes, radiologist masks. `check_data.py` tests the result.
2. `ignore_types.py $S`: kinds of findings on the ignore list.
   `decide.py $S` applies the decision rules of the protocol to the tuning runs and writes `design.json`.
3. `enqueue_all.sh $S s1_main full s2_main ablation audit s1_side s2_side standard` queues the study in this order. It uses `make_main_tasks.py $S <part>`, `enqueue.py $S <part> config.json main`, `queue_dyn.py $S live_queue.jsonl 4 <log>`: all training runs, one core each. `merge_parts.py` joins the two halves of a run.
   `progress.py $S` shows what is done. When all runs are finished and `efficiency.py $S 200 $S/results/efficiency.json` has run on an idle machine, `after_main.sh $S` runs steps 4 and 5 in one go.
4. `analyse.py`, `pseudo_kinds.py`, `subgroups.py`, `audit.py` + `audit_stats.py`, `check_cam.py`, `efficiency.py`, `receptive_field.py`: every number in the paper.
5. `paper_tables.py`, `paper_numbers.py`, `fig_design.py`, `fig_results.py`, `fig_audit.py`: tables, in-text numbers, figures.

Settings are in `config.json` (training), `config_audit.json` (explanations) and `design.json` (label shares). There are no hidden defaults.
`PROTOCOL.md` is the plan written before the main runs, with dated amendments. `TUNING_LOG.md` lists every tuning run.

## Training kernels
`train_kernels/build.sh` compiles four small C++ files (needs g++ and a processor with AVX-512). Run it once before anything else.
- `bnrelu.cpp`: batch norm + ReLU while training. `dwconv.cpp`: gradient of the depthwise convolutions. `first_block.cpp`: the first two convolutions with the batch norm and ReLU between them. Together they cut the time of a training step to about a third. The formulas are PyTorch's; `test_kernel.py` and `test_network.py` compare both with double precision.
- `score.cpp`: LiteNoduleNet3D in evaluation mode, one cube at a time, for scoring and for the teacher network of Mean Teacher and FixMatch. `test_scorer.py` compares it, OpenVINO and PyTorch with double precision.
PyTorch 2.15 adds up to two million values in single precision in the batch norm of the first layer, so its gradients there are off by about 1 %; the kernels add in double precision.
Without AVX-512: in `nets.py`, replace `bn_relu(b, x)` by `torch.relu(b(x))`, `dw_conv(c, x)` by `c(x)` and `first_usable(...)` by `False`, and set `"engine": "torch"` or `"openvino"` in config.json.

## Tests
`test_froc.py` (scoring against the official LUNA16 script), `test_stats.py` (bootstrap, Holm), `test_analyse.py` (whole analysis on synthetic predictions with known answers), `test_explain.py` (explanation methods on a network with a known answer), `test_engine.py` (fast scoring against PyTorch), the tests in `train_kernels/`, `smoke_all.py` (one tiny task of every kind on real cubes), `smoke_split.sh` (split runs equal single runs exactly).

## Software
Python 3.12, torch 2.15.0, numpy 2.5.5, pandas 3.1.2, scipy 1.18.1, scikit-learn 1.10.0, scikit-image 0.26.0, shap 0.54.1, captum 0.9.0, pydicom 3.0.2, pyarrow 26.0.1, matplotlib 3.11.2, openvino 2026.5.1 (scoring of the first four full-label networks and of the standard-convolution networks), g++ 13.3.0.

## Data check on the extended list (15:36 UTC)
888 scans, 754,975 cubes, 1,557 nodule cubes, 0 problems. Mask-equivalent against LUNA16 diameter: Pearson r 0.998, median difference -0.20 mm (n = 1,557). Every nodule candidate has a non-empty reference mask, from 2 (1 case), 3 (505), 4 (1,044) or 5 (7) outlines. One scan has uneven slice spacing (largest step 0.75 mm off); it was read with its true positions.
