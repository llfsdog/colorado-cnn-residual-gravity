# Final manuscript → code

Target: `JSTARS_manuscript_12-19_final.docx`, fingerprint in `provenance/documents.json`.
Source filenames predate final renumbering and are retained for traceability.

| Final item | Source/entry point | Notes |
|---|---|---|
| Fig. 1, remove–compute–restore | `figures/diagrams/fig1_workflow.py` | Author diagram source; final layout manually adjusted |
| Fig. 2, architecture | `figures/diagrams/fig2_cnn_architecture.py`, `cnn/CNN_tanh.py` | Model source is authoritative for layer ordering |
| Figs. 3–4, area/inputs | `figures/fig3_fig4_inputs.py` | Also input statistics and class fractions |
| Fig. 5, experimental workflow | `figures/fig5_framework.py` | Final v7 source |
| Fig. 6, blocked splits | `figures/figS1_figS2_covariance_splits.py` | Former Fig. S2 |
| Fig. 7, covariance | same script; `baselines/01_covariance.py`, `lsc_lib.py` | Former Fig. S1 |
| Fig. 8, distance accuracy | `figures/fig6_accuracy_vs_distance.py`; `baselines/distance/02_combine.py` | 4 block sizes × 5 seeds = 20 blocked splits |
| Fig. 9, uncertainty | `figures/fig7_mc_dropout_uncertainty.py`; `cnn/mc_dropout_uq.py`, `calibrate_mc_dropout.py` | T=100; τ fitted on validation |
| Figs. 10–11, maps | `figures/fig8_fig9_maps.py`; `figures/grid_restore/` | Final residual grid is LSC |
| Table I, inputs | `figures/fig3_fig4_inputs.py`, `reduction/build_labels.py`, `landcover/resample_mode.py` | Raw N=59,303; cleaned N=57,114 |
| Table II, benchmarks | `baselines/01_covariance.py`–`05_report.py`; `cnn/scripts/run_ablation.sh` | Main LSC/kNN condition on train+validation |
| Table III, ablation | `cnn/scripts/run_ablation.sh`, `cnn/ablation_table.py` | 11 configurations; five seeds; ordinal land cover |
| Table IV, distance skill | `cnn/scripts/run_distance.sh`; `baselines/distance/01_baselines_distance.py`, `02_combine.py` | Main distance baselines use train only; train+validation sensitivity is separate |

Other numerical text uses `cnn/scripts/run_lambda_scan.sh`, `run_permutation.sh`,
`run_hetero_block.sh`, `dnn_rtm_error/`, and `reduction/`. See the reviewer mapping.

## Experiment identity

The final label table is archived `sample_v2_oldorthoRTM.csv`, exposed to portable scripts as
`$CRG_DATA/sample.csv`. Historical MD5: `4c2ff5639965e7c11efacf4c18b365a4`;
SHA-256 and source are in the input manifest. Do not substitute old `data/sample.csv` or
later `sample_v3_orthoH_final.csv` as the CNN input.

Principal historical trees are `results_v3lc` and `results_v3lc_onehot`. Distance seeds
789/2024 also reside in `results_v3lc_dist5`; final aggregation is `out_v4_5seed`.
Applicable terrain-only and heteroscedastic runs were reused from `results_v2labels`:
masked land cover does not affect their inputs. Provenance records this reuse.

GSVS17 independent validation was not performed; it is a future extension. Manual equation
formatting, references and caption editing are not separate numerical experiments.
