#!/bin/bash
# after_main.sh SCRATCH : everything that follows the training runs: tables, numbers, audit statistics, figures, supplement, manuscript sections. Needs efficiency.json (measured on an idle machine). Stops at the first error.
set -euo pipefail; S=$1; PY=$S/mm/root/envs/ct/bin/python; O=$S/results; W=$S/work; cd $W
$PY audit_stats.py $S $O $O > $O/audit_stats.txt; ./finish_main.sh $S; $PY fig_audit.py $S $S/runs/main $O $S/paper/fig; $PY make_supplement.py $S $O $S/paper/tables $S/paper/supplement.md; $PY $S/paper/render.py; ls $S/paper/fig/*_look.png
