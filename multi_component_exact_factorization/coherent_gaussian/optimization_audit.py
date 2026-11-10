"""Reproducible same-equation audit against an immutable pre-optimization git revision.

The old modules are loaded in a separate namespace for TESTING ONLY. Neither
trajectory consumes the other trajectory or any QD reference. A git checkout
containing the baseline object is required for this developer audit, not for
normal compare/production commands.
"""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import types
import numpy as np
from scipy.integrate import DOP853

from ..pen_perspectives_2026.model import AU_FS
from ..pen_perspectives_2026.resonance import paper_config
from ..pen_ctmqc_2026.core import Engine, Settings
from .core import overlap
from .fast import OptimizedGaussianPOL

BASELINE = 'd23c8a7aba944241b2112a8fe7351376f8482188'


def load_baseline(revision=BASELINE):
    """Read trusted repository code at a specific commit; no checkout/mutation."""
    package = __package__
    modules = {}
    for stem in ('core', 'models', 'compare'):
        path = 'multi_component_exact_factorization/coherent_gaussian/'+stem+'.py'
        source = subprocess.check_output(['git', 'show', revision+':'+path], text=True)
        source = source.replace('from .core import', 'from ._audit_baseline_core import')
        source = source.replace('from .models import', 'from ._audit_baseline_models import')
        name = package+'._audit_baseline_'+stem
        mod = types.ModuleType(name)
        mod.__package__ = package
        mod.__file__ = revision+':'+path
        sys.modules[name] = mod
        exec(compile(source, mod.__file__, 'exec'), mod.__dict__)
        modules[stem] = mod
    return modules


def perturbed_state(y, engine):
    """Nonzero history/mixed-state RHS test, not a claimed physical solution."""
    rng = np.random.default_rng(923)
    rows = y.copy().reshape(engine.n, engine.width)
    rows[:, 0] += 1.7  # Near avoided crossing, not just vacuum at initial R.
    rows[:, 1] += 5
    rows[:, 2:2+engine.K] *= .45
    d = rows[:, 2+engine.K:2+3*engine.K].reshape(engine.n, 2, engine.K)
    d += .08*(rng.normal(size=d.shape)+1j*rng.normal(size=d.shape))
    for i in range(engine.n):
        z = rows[i, 2:2+engine.K]
        d[i] /= np.sqrt(np.einsum('ki,ij,kj', d[i].conj(), overlap(z), d[i]).real)
    rows[:, 2+3*engine.K:] = rng.normal(size=(engine.n, 2*engine.c.nf))*3
    return rows.ravel()


def benchmark(baseline, out, K_values=(1,2,4,8), ntraj=16, nf=12, repeats=20):
    records = []
    c = paper_config('nonadiabatic', 'on', nf=nf, nr=32, g=.01, dse=False)
    s = Settings(perspective='pol', ntraj=ntraj, initial='bare')
    for K in K_values:
        old = baseline['compare'].GaussianPOL(c, s, K, 1e-5, 1e-6)
        new = OptimizedGaussianPOL(c, s, K, 1e-5, 1e-6)
        y = old.initial()
        np.testing.assert_allclose(new.initial(), y, atol=2e-13, rtol=2e-13)
        for label, value in [('initial', y), ('mixed_near_crossing', perturbed_state(y, old))]:
            f0, f1 = old.rhs(0, value), new.rhs(0, value)
            np.testing.assert_allclose(f1, f0, atol=2e-9, rtol=2e-7)
            timing = {key: [] for key in ('before', 'after', 'native_pol', 'cached_pol', 'native_el')}
            native = old.native_state(value)
            pol = Engine(c, s)
            el = Engine(c, Settings(perspective='el', ntraj=ntraj, initial='bare'))
            el_state = el.initial()
            calls = dict(before=lambda: old.rhs(0, value), after=lambda: new.rhs(0, value),
                native_pol=lambda: pol.evaluate(native, old.anchor),
                cached_pol=lambda: new.engine.evaluate(native, new.anchor),
                native_el=lambda: el.evaluate(el_state, el_state['anchor']))
            # Interleave timing order to limit thermal/load bias. All figures
            # are RHS-only; EL is at its own initial state, not the same state.
            for call in calls.values():
                call()
            for rep in range(repeats):
                order = list(calls) if rep % 2 else list(calls)[::-1]
                for name in order:
                    start = time.perf_counter()
                    calls[name]()
                    timing[name].append(time.perf_counter()-start)
            median = {k: float(np.median(v)) for k,v in timing.items()}
            row = dict(K=K, ntraj=ntraj, nf=nf, state=label,
                max_rhs_abs_difference=float(np.max(abs(f1-f0))), seconds=median,
                speedup=median['before']/median['after'], raw_timings=timing)
            records.append(row)
            print('RHS', K, label, 'speedup', round(row['speedup'], 3), flush=True)
    (out/'rhs_benchmark.json').write_text(json.dumps(records, indent=2)+'\n')
    return records


def integrate(engine, end_fs, every_fs):
    """Exact same DOP853 tolerances/reset timing as the existing comparison."""
    start = time.perf_counter()
    y0 = engine.initial()
    solver = DOP853(engine.rhs, 0, y0, end_fs/AU_FS, rtol=2e-6, atol=2e-8, max_step=.5)
    times = np.unique(np.r_[np.arange(0, end_fs, every_fs), end_fs])
    rows, states = [], []
    accepted = 0
    for target in times/AU_FS:
        while solver.t < target and solver.status == 'running':
            solver.step()
            if solver.status == 'failed':
                raise RuntimeError('Adaptive integration failed')
            engine.accept(solver)
            accepted += 1
        y = solver.y if target == solver.t else solver.dense_output()(target)
        states.append(y.copy())
        row = engine.observable(y)
        row['t_fs'] = float(target*AU_FS)
        rows.append(row)
        print(type(engine).__name__, 'saved', round(row['t_fs'], 3), 'fs; calls', engine.calls, flush=True)
    states = np.asarray(states)
    end = states[-1].reshape(engine.n, engine.width)
    begin = y0.reshape(engine.n, engine.width)
    report = dict(wall_seconds=time.perf_counter()-start, nfev=engine.calls,
        accepted_steps=accepted, history_resets=engine.history_resets,
        last_saved_fs=rows[-1]['t_fs'], max_tail=engine.max_tail,
        max_norm_rate=engine.max_norm_rate,
        max_R_displacement=float(np.max(abs(end[:,0]-begin[:,0]))),
        max_P_change=float(np.max(abs(end[:,1]-begin[:,1]))),
        max_energy_drift=float(max(abs(r['energy']-rows[0]['energy']) for r in rows)),
        status='COMPLETE_NOT_CERTIFIED')
    return rows, states, report


def pilot(baseline, out, end_fs=1., every_fs=.25, K=4, ntraj=8, nf=8):
    c = paper_config('nonadiabatic', 'on', nf=nf, nr=32, dt=.05, g=.01, dse=False)
    s = Settings(perspective='pol', ntraj=ntraj, initial='bare')
    a = baseline['compare'].GaussianPOL(c, s, K, 1e-5, 1e-6)
    b = OptimizedGaussianPOL(c, s, K, 1e-5, 1e-6)
    saved = []
    for name, engine in [('before', a), ('after', b)]:
        rows, states, report = integrate(engine, end_fs, every_fs)
        (out/(name+'_metrics.json')).write_text(json.dumps(rows, indent=2)+'\n')
        (out/(name+'_summary.json')).write_text(json.dumps(report, indent=2)+'\n')
        np.savez_compressed(out/(name+'_states.npz'), y=states, t_fs=[r['t_fs'] for r in rows])
        saved.append((rows, states, report))
    errors = {}
    for key in ('R_mean', 'R_sd', 'energy', 'photon_number', 'bo_population', 'pol_population'):
        v0, v1 = (np.array([r[key] for r in item[0]]) for item in saved)
        errors[key] = float(np.max(abs(v0-v1)))
    complex_errors = []
    for y0, y1 in zip(saved[0][1], saved[1][1]):
        f0, f1 = a.native_state(y0)['coeff'], b.native_state(y1)['coeff']
        complex_errors.append(float(np.max(np.linalg.norm(f0-f1, axis=1))))
    result = dict(before=saved[0][2], after=saved[1][2], max_observable_difference=errors,
        max_complex_state_l2=float(max(complex_errors)),
        speedup=saved[0][2]['wall_seconds']/saved[1][2]['wall_seconds'],
        settings=dict(physics=asdict(c), ensemble=asdict(s), K=K,
            regularization=1e-5, rtol=2e-6, atol=2e-8, max_step_au=.5, tail_tolerance=1e-6),
        note='Same-equation implementation audit, NOT accuracy versus exact QD or convergence certification.')
    (out/'pilot_comparison.json').write_text(json.dumps(result, indent=2)+'\n')
    render(out, saved, complex_errors)
    # Physical-state comparisons, not ill-conditioned empty Gaussian parameter
    # comparisons. Report the actual deviations even if this audit fails.
    if max(errors.values()) > 1e-5 or max(complex_errors) > 2e-5:
        raise AssertionError('Same-equation pilot deviates beyond the audit tolerance; inspect JSON')
    return result


def render(out, saved, complex_errors):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), layout='constrained')
    keys = [('R_mean', r'$\langle R\rangle$ ($a_0$)'),
            ('photon_number', r'$\langle N\rangle$'), ('energy', 'Energy (Ha)')]
    for name, item, style in zip(('Before', 'Optimized'), saved, ('-', '--')):
        t = [r['t_fs'] for r in item[0]]
        for ax, (key, label) in zip(axes.flat, keys):
            ax.plot(t, [r[key] for r in item[0]], style, label=name, lw=2)
            ax.set(xlabel='t (fs)', ylabel=label)
            ax.legend()
    if np.all(np.asarray(complex_errors) == 0):
        axes[1,1].plot(t, complex_errors, color='tab:purple', lw=2)
        axes[1,1].set_ylim(-1e-15, 1e-15)
        axes[1,1].text(.05, .9, 'Identical saved states (difference = 0)',
                      transform=axes[1,1].transAxes)
    else:
        axes[1,1].semilogy(t, np.maximum(complex_errors, 1e-16), color='tab:purple', lw=2)
        axes[1,1].text(.05, .06, 'Display floor: 1e-16; raw values in JSON/NPZ',
                      transform=axes[1,1].transAxes, fontsize=9)
    axes[1,1].set(xlabel='t (fs)', ylabel='Max trajectory state difference (L2)',
                  title='Before vs optimized (not QD error)')
    fig.suptitle('Moving-nucleus Gaussian-POL: unchanged equations', fontsize=17)
    fig.savefig(out/'optimization_audit.png', dpi=180)
    fig.savefig(out/'optimization_audit.pdf')
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--baseline', default=BASELINE)
    p.add_argument('--end-fs', type=float, default=1.)
    p.add_argument('--every-fs', type=float, default=.25)
    p.add_argument('--K', type=int, default=4)
    p.add_argument('--ntraj', type=int, default=8)
    p.add_argument('--nf', type=int, default=8)
    p.add_argument('--benchmark-only', action='store_true')
    p.add_argument('--skip-benchmark', action='store_true')
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    baseline = load_baseline(a.baseline)
    (a.out/'audit_config.json').write_text(json.dumps(dict(
        baseline_revision=a.baseline, command=sys.argv, python=sys.executable,
        source_sha=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        package_sha256=hashlib.sha256(b''.join(f.read_bytes() for f in sorted(Path(__file__).parent.glob('*.py')))).hexdigest(),
        numpy=np.__version__, unmodified_physics=True), indent=2)+'\n')
    if not a.skip_benchmark:
        benchmark(baseline, a.out)
    if not a.benchmark_only:
        pilot(baseline, a.out, a.end_fs, a.every_fs, a.K, a.ntraj, a.nf)


if __name__ == '__main__':
    main()
