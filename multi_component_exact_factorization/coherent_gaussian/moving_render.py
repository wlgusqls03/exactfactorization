"""Moving-R Gaussian snapshots/movies, reconstructed AFTER propagation.

The q points below are display points, not propagated variables. Conditional
quantities follow ONE labeled trajectory; they are not a unique full nuclear
wavefunction or exact MCEF scalar. No unavailable outer EF fields are inferred.
"""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter, writers
from matplotlib.ticker import MaxNLocator

from .core import State, evaluate
from .cost import timed_section, render_receipt
from .render import style, COLORS, NAMES
from ..pen_perspectives_2026.model import Config, electronic


def prepare_moving(root, trajectory=None, nq_plot=401):
    """Read compact z,d checkpoints; evaluate coherent interference analytically."""
    root = Path(root)
    cfg = json.loads((root/'config.json').read_text())
    c = Config(**cfg['physics'])
    K, ntraj = cfg['K'], cfg['ntraj']
    width = 2+3*K+2*c.nf
    with np.load(root/'gaussian/states.npz') as archive:
        t = archive['t_fs'].copy()
        rows = archive['y'].reshape(len(t), ntraj, width).copy()
    if not len(t) or not np.all(np.isfinite(rows)):
        raise ValueError('No finite saved Gaussian frames to render')
    R = rows[:, :, 0].real
    # A persistent member, not a nearest-to-mean reselection at each frame.
    if trajectory is None:
        trajectory = int(np.argmin(abs(R[0]-np.mean(R[0]))))
    if not 0 <= trajectory < ntraj:
        raise ValueError('Trajectory index outside saved ensemble')
    sigma = 1/np.sqrt(2*c.omega)
    z = rows[:, trajectory, 2:2+K]
    centers = 2*sigma*z.real
    q = np.linspace(min(-5*sigma, centers.min()-4*sigma),
                    max(5*sigma, centers.max()+4*sigma), nq_plot)
    density, population, momentum = [], [], []
    for i in range(len(t)):
        s = State.unpack(rows[i, trajectory, 2:2+3*K], 2, K)
        G, Gq, amplitude, conditional = evaluate(s, q, sigma)
        rho = amplitude**2
        mask = rho > 1e-5*rho.max()
        U = np.linalg.eigh(electronic(c, np.array([R[i, trajectory]]))[0])[1][0]
        bo = conditional@U.conj()
        pop = abs(bo)**2
        pop[~mask] = np.nan
        aq = np.imag(np.sum(G.conj()*Gq, axis=1))/np.maximum(rho, 1e-100)
        aq[~mask] = np.nan
        density.append(rho); population.append(pop); momentum.append(aq)
    series = {}
    for name in COLORS:
        path = root/name/'metrics.json'
        if path.exists():
            saved = json.loads(path.read_text())
            if saved:
                series[name] = saved
    return dict(config=cfg, t=t, R=R, trajectory=trajectory, q=q, centers=centers,
                density=np.asarray(density), population=np.asarray(population),
                momentum=np.asarray(momentum), series=series)


def render_moving(root, movies=False, trajectory=None, snapshot_every_fs=5.):
    """Six readable panels; all axis limits fixed over the saved sequence."""
    root = Path(root)
    if not (root/'gaussian/states.npz').exists():
        # EL/POL-only comparisons still get their ordinary summary figure.
        print('Moving Gaussian media unavailable: no Gaussian checkpoint', flush=True)
        return None
    if snapshot_every_fs <= 0:
        raise ValueError('Positive snapshot interval required')
    timings = {}
    with timed_section(timings, 'prepare'):
        data = prepare_moving(root, trajectory)
    style()
    t, q, R = data['t'], data['q'], data['R']
    cfg, chosen = data['config'], data['trajectory']
    out = root/'plots'/'moving_gaussian'
    out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(19, 11))
    fig.subplots_adjust(left=.065, right=.985, bottom=.12, top=.86, hspace=.43, wspace=.28)
    rho_max = 1.12*data['density'].max()
    margin = max(.1, .08*np.ptp(R))
    rlim = (float(R.min()-margin), float(R.max()+margin))
    xend = max(float(t[-1]), .01)
    # Use only the actually saved common interval in the movie; no extrapolation.
    def trace_limits(key, index=None, drift=False):
        values = []
        for saved in data['series'].values():
            subset = [r for r in saved if r['t_fs'] <= t[-1]+1e-8]
            v = np.asarray([r[key][index] if index is not None else r[key] for r in subset])
            if drift and len(v): v = v-v[0]
            values.extend(v)
        lo, hi = min([0.]+values), max([0.]+values)
        pad = max(1e-7, .08*(hi-lo))
        return lo-pad, hi+pad
    nlim = trace_limits('photon_number')
    elim = trace_limits('energy', drift=True)

    def draw(i):
        for ax in axes.flat: ax.clear()
        fig.suptitle('Moving-nucleus Gaussian CTMQC | '
                     f'K={cfg["K"]}, Ntraj={cfg["ntraj"]}, t={t[i]:.2f} fs\n'
                     f'Trajectory {chosen}: R={R[i, chosen]:.3f} a0 | '
                     f'{cfg.get("tangent_solver", "schur")}; no propagation q grid', fontsize=19)
        ax = axes[0, 0]
        ax.fill_between(q, data['density'][i], color='.65', alpha=.5)
        ax.plot(q, data['density'][i], color=COLORS['gaussian'])
        for center in data['centers'][i]: ax.axvline(center, color='.55', lw=.7, ls=':')
        ax.set(title=r'(A) Conditional $|\Lambda_{R^{(I)}}|^2$',
               xlabel=r'$q_c$ (a.u.)', ylabel='Density', xlim=(q[0], q[-1]), ylim=(0, rho_max))
        ax = axes[0, 1]
        for k, color in enumerate(('#0072b2', '#d55e00')):
            ax.plot(q, data['population'][i, :, k], color=color, label=rf'$|C_{{S_{k}}}|^2$')
        ax.set(title='(B) Conditional BO populations', xlabel=r'$q_c$ (a.u.)',
               ylabel='Probability', xlim=(q[0], q[-1]), ylim=(-.03, 1.03))
        ax.legend(loc='upper right')
        ax = axes[0, 2]
        # Limit displayed spaghetti only, not the computed ensemble statistics.
        for member in np.unique(np.linspace(0, R.shape[1]-1, min(24, R.shape[1])).astype(int)):
            ax.plot(t, R[:, member], color='.65', lw=1., alpha=.7)
        ax.plot(t, R[:, chosen], color=COLORS['gaussian'], lw=2.5)
        ax.scatter([t[i]], [R[i, chosen]], color=COLORS['gaussian'], s=40)
        ax.set(title=f'(C) Nuclear paths; highlighted I={chosen}', xlabel='t (fs)',
               ylabel='R (a0)', xlim=(0, xend), ylim=rlim)
        for ax, key, label, title, limits in (
            (axes[1, 0], 'photon_number', r'$\langle n\rangle$', '(D) Photon observable', nlim),
            (axes[1, 1], 'bo_population', r'$P_{S_1}$', '(E) Ensemble BO population', (-.03, 1.03)),
            (axes[1, 2], 'energy', 'Energy change (Ha)', '(F) CT total-energy drift', elim)):
            for name, saved in data['series'].items():
                tx = np.array([r['t_fs'] for r in saved])
                value = np.array([r[key][1] if key=='bo_population' else r[key] for r in saved])
                if key=='energy': value -= value[0]
                ax.plot(tx, value, color=COLORS[name], label=NAMES[name],
                        ls='--' if name=='gaussian' else '-')
            ax.axhline(0, color='.5', lw=.8, ls='--')
            ax.set(title=title, xlabel='t (fs)', ylabel=label, xlim=(0, xend), ylim=limits)
        for ax in [axes[0, 2], *axes[1]]: ax.axvline(t[i], color='.3', lw=1, ls=':')
        if nlim[0] < -.01 and 'el' in data['series']:
            axes[1,0].text(.03,.03,'EL: finite Wigner sample can give a negative estimator',
                           transform=axes[1,0].transAxes,fontsize=9,color='.3')
        for ax in axes.flat:
            ax.xaxis.set_major_locator(MaxNLocator(6))
            ax.yaxis.set_major_locator(MaxNLocator(5))
            ax.tick_params(labelsize=12)
        # Figure-level legend does not cover packet structure.
        for legend in list(fig.legends): legend.remove()
        handles, labels = axes[1, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(.5, .015), ncol=4)

    targets = np.r_[np.arange(t[0], t[-1], snapshot_every_fs), t[-1]]
    indices = sorted(set(int(np.argmin(abs(t-target))) for target in targets))
    files = []
    try:
        with timed_section(timings, 'snapshots'):
            for i in indices:
                draw(i)
                path = out/f'moving_{i:05d}.png'
                fig.savefig(path, dpi=180); files.append(path)
            path = out/'moving_summary.pdf'
            fig.savefig(path); files.append(path)
        if movies:
            with timed_section(timings, 'movie'):
                if writers.is_available('ffmpeg'):
                    path = out/'moving_dynamics.mp4'
                    with FFMpegWriter(fps=8, bitrate=2600).saving(fig, str(path), 100) as writer:
                        for i in range(len(t)): draw(i); writer.grab_frame()
                    files.append(path)
                else:
                    path = out/'movie_unavailable.txt'
                    path.write_text('ffmpeg unavailable; PNG/PDF retained.\n'); files.append(path)
    finally:
        plt.close(fig)
    receipt = render_receipt(out, timings, files, frames=len(t), movie_requested=movies)
    receipt.update(trajectory=chosen, snapshot_indices=indices,
                   display_q_points=len(q), nuclear_trajectory_moves=bool(np.ptp(R[:, chosen])>0),
                   caveat='Conditional trajectory reconstruction, NOT exact MCEF outer fields. EL photon trace is its classical Wigner estimator.')
    (out/'media_manifest.json').write_text(json.dumps(receipt, indent=2)+'\n')
    print(f'MOVING MEDIA {out}: {len(indices)} PNGs; movie={movies}; {timings}', flush=True)
    return receipt
