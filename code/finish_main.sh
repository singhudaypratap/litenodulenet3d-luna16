#!/bin/bash
# finish_main.sh SCRATCH : after all training runs are done, rebuild every table, number and figure of the paper from the run files. Stops at the first error.
set -euo pipefail; S=$1; PY=$S/mm/root/envs/ct/bin/python; R=$S/runs/main; O=$S/results; W=$S/work; D=$W/design.json; mkdir -p $O $S/paper/tables $S/paper/fig; cd $W
MAIN=$($PY -c "import json; print(json.load(open('$D'))['main'])"); DR=$($PY -c "import json; print(*json.load(open('$D'))['main_draws'])")
for d in $DR; do for f in 0 1 2 3 4; do $PY merge_parts.py $R ssl${MAIN}_d${d}_f$f; done; done
$PY analyse.py $S $R $O $D
( $PY pseudo_kinds.py $S $R $O $D & $PY subgroups.py $S $R $O $D & wait )
$PY tuning_table.py $S $S/paper/tables; $PY paper_tables.py $O $S/paper/tables; $PY paper_numbers.py $S $O $S/paper/numbers.json; $PY $S/paper/design_text.py $S
$PY fig_design.py $S $S/paper/fig; $PY fig_results.py $S $R $O $S/paper/fig
