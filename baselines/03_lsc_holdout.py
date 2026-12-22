"""Step 3 - moving-window LSC at the held-out test points.

For each scheme x seed x covariance model x noise level:
  * remove training mean (value stored by 01_covariance.py), predict the zero-mean
    signal with moving-window LSC (k nearest training points per test point,
    Cholesky solve), restore the mean;
  * report RMSE / R2 (sklearn, identical to the CNN code), the formal error sigma_LSC,
    Pearson/Spearman r between sigma and |error|, coverage, decile-binned RMSE.
Requires out/cov/cov_<scheme>_<seed>.json from 01_covariance.py.
Output: <out>/lsc/<tag>/{metrics_per_run.csv, pred_<scheme>_<seed>_<model>_<noise>.npz}

Usage: python 03_lsc_holdout.py --sample sample.csv --out DIR [--models covfit,gm2] [--noises 0.9,0.3] [--k 400]
"""
import argparse, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common.paths import DATA, RESULTS  # noqa: E402
import json, time
import numpy as np, pandas as pd
from scipy.stats import pearsonr, spearmanr
from lsc_lib import load_clean_sample, get_split, make_table, lsc_predict, metrics, SEEDS, xyz_km

ap = argparse.ArgumentParser()
ap.add_argument('--sample', default=str(DATA / 'sample.csv'))
ap.add_argument('--out', default=str(RESULTS / 'baselines'))
ap.add_argument('--schemes', default='random,block')
ap.add_argument('--seeds', default=','.join(map(str, SEEDS)))
ap.add_argument('--models', default='covfit,tr4,gm2,hirvonen')
ap.add_argument('--noises', default='0.9,0.3,nugget',
                help="noise SDs in mGal; 'nugget' = sqrt(semivariance) of co-located (<10 m) training pairs")
ap.add_argument('--k', type=int, default=400)
ap.add_argument('--train-only', action='store_true', help='use train only (covariance still from cov_<scheme>_<seed>.json)')
ap.add_argument('--tag', default='main')
ap.add_argument('--n-jobs', type=int, default=24)
ap.add_argument('--save-pred', type=int, default=1)
a = ap.parse_args()
od = os.path.join(a.out, 'lsc', a.tag)
os.makedirs(od, exist_ok=True)
d = load_clean_sample(a.sample)
lon, lat, y = d.longitude.values, d.latitude.values, d.res_g.values
rows = []
csv = os.path.join(od, 'metrics_per_run.csv')
for scheme in a.schemes.split(','):
    for seed in map(int, a.seeds.split(',')):
        cov = json.load(open(os.path.join(a.out, 'cov', f'cov_{scheme}_{seed}.json')))
        tr, te = get_split(d, seed, scheme, use_val=not a.train_only)
        mu = float(y[tr].mean())          # mean of the data actually used
        # distance of each test point to nearest training point (diagnostic for blocked split)
        from scipy.spatial import cKDTree
        Xtr = xyz_km(lon[tr], lat[tr])
        dnn = cKDTree(Xtr).query(xyz_km(lon[te], lat[te]))[0]
        prs = cKDTree(Xtr).query_pairs(0.01, output_type='ndarray')      # co-located (<10 m) pairs
        nug = float(np.sqrt(0.5 * np.mean((y[tr][prs[:, 0]] - y[tr][prs[:, 1]]) ** 2)))
        print(f'[{scheme} {seed}] empirical nugget SD from {len(prs)} co-located training pairs: {nug:.3f} mGal', flush=True)
        for model in a.models.split(','):
            t0 = time.time()
            tab = make_table(model, cov['models'][model]['params'])
            t_tab = time.time() - t0
            for noise_tok in a.noises.split(','):
                noise = nug if noise_tok == 'nugget' else float(noise_tok)
                t1 = time.time()
                s, sig, rad = lsc_predict(lon[te], lat[te], lon[tr], lat[tr], y[tr] - mu, tab,
                                          noise_sd=noise, k=a.k, n_jobs=a.n_jobs)
                t_pred = time.time() - t1
                p = s + mu
                err = p - y[te]
                ae = np.abs(err)
                sig_tot = np.sqrt(sig ** 2 + noise ** 2)
                m = metrics(y[te], p)
                q = np.quantile(sig, np.linspace(0, 1, 11))
                dec = np.clip(np.searchsorted(q, sig, side='right') - 1, 0, 9)
                dec_rmse = [float(np.sqrt(np.mean(err[dec == i] ** 2))) if np.any(dec == i) else np.nan for i in range(10)]
                dec_sig = [float(np.sqrt(np.mean(sig_tot[dec == i] ** 2))) if np.any(dec == i) else np.nan for i in range(10)]
                row = dict(scheme=scheme, seed=seed, model=model, noise_setting=noise_tok, noise=noise, k=a.k,
                           n_train=len(tr), mean_removed=mu, **m,
                           sigma_lsc_mean=float(sig.mean()), sigma_lsc_rms=float(np.sqrt(np.mean(sig ** 2))),
                           sigma_tot_rms=float(np.sqrt(np.mean(sig_tot ** 2))),
                           pearson_sig_abserr=float(pearsonr(sig, ae)[0]),
                           spearman_sig_abserr=float(spearmanr(sig, ae)[0]),
                           cover_1sig=float(np.mean(ae <= sig_tot)), cover_2sig=float(np.mean(ae <= 2 * sig_tot)),
                           z_std=float(np.std(err / sig_tot)),
                           win_radius_med_km=float(np.median(rad)), win_radius_p95_km=float(np.percentile(rad, 95)),
                           dist_nn_train_med_km=float(np.median(dnn)),
                           decile_rmse=json.dumps(dec_rmse), decile_sigtot_rms=json.dumps(dec_sig),
                           t_table_s=t_tab, t_pred_s=t_pred, n_jobs=a.n_jobs)
                rows.append(row)
                pd.DataFrame(rows).to_csv(csv, index=False)
                if a.save_pred:
                    np.savez_compressed(os.path.join(od, f'pred_{scheme}_{seed}_{model}_{noise_tok}.npz'),
                                        test_idx=te, y=y[te], pred=p, sigma_lsc=sig, win_radius_km=rad,
                                        dist_nn_train_km=dnn)
                print(f"[{scheme} {seed} {model} noise={noise}] RMSE={m['rmse']:.3f} R2={m['r2']:.3f} "
                      f"sig={sig.mean():.2f} r(sig,|e|)={row['pearson_sig_abserr']:.2f} "
                      f"cov1={row['cover_1sig']:.2f} Rwin={row['win_radius_med_km']:.1f}km "
                      f"t_tab={t_tab:.0f}s t_pred={t_pred:.0f}s", flush=True)
print('done', csv)
