#!/usr/bin/env python3
"""Internal diagnostic figure; not a replacement for any manuscript figure."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as colors
import numpy as np
import pandas as pd

from settings import ROOT, DATA, SPLITS, CODE, INPUTS, REDUCTION, GGM_DATA, GRAFLAB, TGF



def main():
    source = ROOT / 'outputs/paired_results_2000.csv'
    d = pd.read_csv(source)
    assert len(d) == 2000 and d.notna().all().all()
    scenarios = [('egm96', 'EGM96 scenario', '#0072B2'),
                 ('navd88', 'NAVD88 scenario', '#9C3D10')]
    values = np.concatenate([d[f'delta_residual_{s}'] for s,_,_ in scenarios])
    vmin, vmax = float(values.min()), float(values.max())
    norm = colors.Normalize(vmin=vmin, vmax=vmax)
    with plt.rc_context({'font.family':'DejaVu Sans', 'font.size':10,
                         'axes.titlesize':11, 'axes.labelsize':10,
                         'svg.fonttype':'none', 'figure.facecolor':'white'}):
        fig, ax = plt.subplots(2, 2, figsize=(10.4, 7.1), layout='constrained')
        for col, (scenario, name, color) in enumerate(scenarios):
            y = d[f'delta_residual_{scenario}'].values
            sc = ax[0,col].scatter(d.longitude, d.latitude, c=y, s=8, cmap='cividis',
                                  norm=norm, edgecolors='none')
            ax[0,col].set(xlabel='Longitude (degrees)', ylabel='Latitude (degrees)',
                          title=f'({chr(97+col)}) {name}')
            ax[0,col].set_aspect(1/np.cos(np.deg2rad(d.latitude.mean())))
            ax[0,col].set_xlim(-110.15,-101.85)
            ax[0,col].set_ylim(34.85,40.15)
            ax[1,col].scatter(d.H_original, y, s=9, color=color, alpha=.5,
                              edgecolors='none', marker='o' if col==0 else '^')
            ax[1,col].axhline(0, color='#404040', lw=.8)
            ax[1,col].axhline(y.mean(), color='#202020', lw=1, ls='--')
            ax[1,col].set(xlabel='Supplied station height (m)',
                          ylabel='Residual change (mGal)',
                          title=f'({chr(99+col)}) Mean = {y.mean():+.3f}, SD = {y.std(ddof=1):.3f} mGal')
            ax[1,col].set_ylim(min(vmin,0)-.05, max(vmax,0)+.05)
            ax[1,col].set_xlim(d.H_original.min()-50,d.H_original.max()+50)
            ax[1,col].spines[['top','right']].set_visible(False)
        fig.colorbar(sc, ax=ax[0,:], location='right', label='Residual change (mGal)', shrink=.9)
        fig.suptitle('Conditional height sensitivity: 2,000 fixed stations', fontsize=14)
        provenance = dict(audience='Internal experiment diagnostic, not a journal submission figure',
            source_data=str(source), n_stations=2000,
            transformations=['delta residual = -delta GGM -delta RTM',
                'No points excluded; no smoothing or binning', 'Shared map color limits and shared scatter axes'],
            uncertainty='SD describes station-to-station spread, not a confidence interval',
            baseline='Current stored H+zeta GGM and supplied-H RTM',
            source_datum='Unknown; both displayed interpretations are conditional',
            export_backend='matplotlib.savefig')
        for ext in ['png', 'svg']:
            fig.savefig(ROOT / f'outputs/height_sensitivity_diagnostic.{ext}', dpi=200, facecolor='white')
        (ROOT / 'outputs/height_sensitivity_diagnostic.provenance.json').write_text(json.dumps(provenance, indent=2))
        plt.close(fig)
    (ROOT / 'outputs/figure_description.txt').write_text(
        'Internal diagnostic figure, 2,000 fixed stations. Top panels show station locations '
        'colored by scenario-minus-baseline residual change, using identical color limits. '
        'Bottom panels show every station against supplied height. Dashed lines mark scenario '
        'means and solid horizontal lines mark zero. SD is spatial spread across stations, '
        'not statistical uncertainty. No values are excluded, smoothed, or binned. '
        'Both datum interpretations are hypothetical; the source datum remains unknown.\n')


if __name__ == '__main__':
    main()
