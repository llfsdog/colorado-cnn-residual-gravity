#!/bin/bash
# Summary tables: ablation table (random and blocked), results_master.csv per tree,
# lambda scan and temperature-scaling summaries.
source "$(dirname "$0")/_common.sh"
$PY "$CNN_DIR/ablation_table.py" --res "$RES"
$PY "$CNN_DIR/collect_tables.py" --res "$RES"
