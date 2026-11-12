"""Reproducible fixed-R K/eta audit; all reference data are diagnostics only.

This does not certify moving-nucleus CTMQC or replace its force closure.
Use a fresh output directory. Failed cases are recorded, never hidden.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .experiment import run
from .models import Pen


def summarize(case, name):
    summary = json.loads((case/'summary.json').read_text())
    config = json.loads((case/'config.json').read_text())
    rows = json.loads((case/'metrics.json').read_text())
    paired_error = lambda a, b: max((abs(r[a]-r[b]) for r in rows if a in r and b in r), default=None)
    return dict(name=name, **summary, K=config['K'], tikhonov=config['tikhonov'],
        model=config['physics']['r1'] == config['physics']['r2'] and 'rabi' or 'nonadiabatic',
        max_density_l1=max((r['density_l1'] for r in rows), default=None),
        max_population_error=paired_error('excited_population','reference_excited_population'),
        max_photon_number_error=paired_error('photon_number','reference_photon_number'),
        complex_propagated_variables=config['complex_propagated_variables'])


def render_summary(root, records, stem='regularization_summary'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from .render import style
    # Keep the established renderer style where available, with readable panels.
    style()
    fig, axes = plt.subplots(2, 3, figsize=(17, 9))
    specs = [('state_l2', 'Complex-state error', 'L2 error'),
             ('density_l1', r'$|\Lambda_R|^2$ error', 'L1 error'),
             ('energy', 'Energy conservation', r'$|E(t)-E(0)|$ (Ha)'),
             ('excited_population', r'$S_1$ population error', 'Absolute error'),
             ('photon_number', 'Photon-number error', 'Absolute error'),
             ('constraint_residual_max', 'Rate-constraint residual', 'Absolute residual')]
    for rec in records:
        rows = json.loads((root/rec['name']/'metrics.json').read_text())
        if not rows:
            continue
        t = np.array([r['t_fs'] for r in rows])
        suffix = f'eta={rec["tikhonov"]:g}' if rec['tangent_solver']=='tikhonov' else 'legacy shape filter'
        label = f'{rec["model"]} K={rec["K"]} {suffix}'
        for ax, (key, title, ylabel) in zip(axes.ravel(), specs):
            if key=='constraint_residual_max' and key not in rows[0]:
                continue  # Legacy has no such constraint receipt; do not fake a zero.
            y = np.array([r.get(key, np.nan) for r in rows])
            if key == 'energy':
                y = abs(y-y[0])
            elif key in ('excited_population', 'photon_number'):
                y = abs(y-np.array([r['reference_'+key] for r in rows]))
            ax.semilogy(t, np.maximum(abs(y), 1e-16), label=label, lw=1.6)
            ax.set(title=title, xlabel='t (fs)', ylabel=ylabel)
    axes[1,2].set_ylim(1e-17,1e-8)  # Do not magnify machine-roundoff fluctuations.
    handles, labels = axes.flat[0].get_legend_handles_labels()
    # Matplotlib 3.6 is still used on the server; avoid newer outside-* locations.
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(.5, .005),
               ncol=3, fontsize=9)
    fig.suptitle('Fixed-R grid-free Gaussian audit — accuracy and conservation are separate', fontsize=17)
    fig.tight_layout(rect=(0., .16, 1., .94))
    fig.savefig(root/(stem+'.png'), dpi=170)
    fig.savefig(root/(stem+'.pdf'))
    plt.close(fig)
    if stem=='regularization_summary' and len(set(r['model'] for r in records))>1:
        for model in sorted(set(r['model'] for r in records)):
            render_summary(root,[r for r in records if r['model']==model],stem+'_'+model)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--models', nargs='+', choices=['nonadiabatic','rabi'], default=['nonadiabatic','rabi'])
    p.add_argument('--components', nargs='+', type=int, default=[4,8])
    p.add_argument('--tikhonov', nargs='+', type=float, default=[1e-3,1e-4])
    p.add_argument('--with-legacy', action='store_true')
    p.add_argument('--end-fs', type=float, default=1.)
    p.add_argument('--every-fs', type=float, default=.25)
    p.add_argument('--max-nfev', type=int, default=60000)
    p.add_argument('--movies', action='store_true')
    p.add_argument('--render-only', action='store_true',
                   help='Rebuild the summary from saved audit_report.json; no propagation.')
    a = p.parse_args()
    if a.render_only:
        records = json.loads((a.out/'audit_report.json').read_text())
        render_summary(a.out, records)
        return
    if (a.end_fs <= 0 or a.every_fs <= 0 or any(k < 1 for k in a.components)
            or any(not np.isfinite(x) or x <= 0 for x in a.tikhonov)):
        p.error('Positive finite times, K and Tikhonov scales are required')
    if a.out.exists():
        raise FileExistsError('Use a fresh audit output directory: '+str(a.out))
    a.out.mkdir(parents=True)
    config = {k: str(v) if isinstance(v, Path) else v for k,v in vars(a).items()}
    (a.out/'audit_config.json').write_text(json.dumps(config, indent=2)+'\n')
    records = []
    for model in a.models:
        cases = [(K, eta, 'tikhonov') for K in a.components for eta in a.tikhonov]
        if a.with_legacy:
            cases += [(a.components[0], 1e-4, 'schur')]
        for K, eta, solver in cases:
            name = f'{model}_K{K}_{solver}_{eta:g}'
            case = a.out/name
            run(Pen(model=model, representation='bo'), K, case, end_fs=a.end_fs,
                every_fs=a.every_fs, energy_constraint=True, tangent_solver=solver,
                tikhonov=eta, max_nfev=a.max_nfev)
            record = summarize(case, name)
            records.append(record)
            (a.out/'audit_report.json').write_text(json.dumps(records, indent=2)+'\n')
            from .render import render_fixed
            if (case/'states.npz').exists():
                render_fixed(case, movies=a.movies)
    render_summary(a.out, records)
    if any(r['status'] != 'COMPLETE_NOT_CERTIFIED' for r in records):
        raise SystemExit(2)


if __name__ == '__main__':
    main()
