# Regression test: stage 1 alone, then stage 2 in two parts that reuse it, must give exactly the predictions of the single run (runs/smoke3).
S=$1; PY=$S/mm/root/envs/ct/bin/python; O=$S/runs/smoke_split; mkdir -p $O; cd $S/work; export OMP_NUM_THREADS=1 MALLOC_MMAP_THRESHOLD_=4294967296 MALLOC_TRIM_THRESHOLD_=8589934592 MALLOC_TOP_PAD_=268435456
C='"kind":"ssl","smoke":true,"frac":0.3,"draw":0,"test":[1],"train":[2,3,4],"override":{"stage1.iters":60,"stage2.iters":30}'
$PY run_task.py $S config_pilot.json $O "{\"name\":\"s1\",\"methods\":[],\"pool\":true,$C}" || exit 1
$PY run_task.py $S config_pilot.json $O "{\"name\":\"smoke_ssl.partA\",\"reuse\":\"s1\",\"carry_stage1\":true,\"methods\":[\"supervised\",\"pl_balanced\"],$C}" &
$PY run_task.py $S config_pilot.json $O "{\"name\":\"smoke_ssl.partB\",\"reuse\":\"s1\",\"carry_stage1\":true,\"methods\":[\"pl_prevalence\",\"oracle\"],$C}" & wait
$PY merge_parts.py $O smoke_ssl
