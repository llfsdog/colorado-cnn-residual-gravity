# Environments and external engines

Use separate environments; do not install both requirement files into a single environment.

- `requirements-cnn.txt`: Python 3.8, original GPU-era PyTorch/scientific stack. CUDA build
  selection depends on the host. CPU packaging validation is documented separately.
- `requirements-analysis.txt`: Python 3.10, geospatial, plotting and baseline dependencies.
  Version pins are inherited from the author's previous release notes; they are not a newly
  solved lockfile or a guarantee that every current platform has matching wheels.
- `dnn_rtm/train_surrogate.py` and `predict_grid.py`: legacy TensorFlow/Keras environment.
  The archived model HDF5 metadata reports Keras **2.4.0**. The original complete TensorFlow
  environment was not recovered. Training uses legacy `Adam(lr=...)` and custom optimization;
  it has not been migrated or retrained as part of packaging. `dnn_rtm_error/` uses an explicitly
  validated NumPy forward pass of the saved dense weights and does not require TensorFlow.
- MATLAB plus compatible GrafLab, TGF/TC_GUI, SIS reader and compiled TGF MEX dependencies
  are needed only for full physical resynthesis. Their kernels are external to this code package.

Environment variables:

| Variable | Meaning |
|---|---|
| `CRG_DATA` | Prepared input root; default repository `data/` |
| `CRG_RESULTS` | New output root; default repository `results/` |
| `CRG_FIGURES` | Optional figure output override |
| `PY`, `MATLAB` | Shell launcher interpreters |
| `GRAFLAB_DIR`, `GL_GGM` | GrafLab directory and EIGEN coefficient file |
| `TGF_DIR`, `SIS_DIR` | TC_GUI/MEX directory and SIS root containing `DEMs_Earth` |
| `CRG_RTM_RESULTS` | RTM output root (typically `CRG_RESULTS/reduction`) |
| `CRG_HEIGHT_RESULTS` | Separate supplemental scenario outputs |
| `RTM_CACHE_DIR` | Production `DEM_MASS` cache with Detailed/Tess/Coarse/Global DEM/REF binaries |
| `CRG_REDUCTION` | Optional reduction audit input root (default `CRG_DATA/reduction`) |
| `CRG_DNN_WEIGHTS` | Predictor model/scaler directory (default `CRG_DATA/dnn_rtm`) |

The TIFF and netCDF stack is large, and float64 windows are retained to reproduce normalization.
A full random one-hot run can allocate tens of GB of host RAM. Run training on an appropriately
sized compute node. Slurm queues, accounts and hardware choices are local configuration, not
portable defaults. Do not interpret small CPU packaging checks as GPU training reproduction.
