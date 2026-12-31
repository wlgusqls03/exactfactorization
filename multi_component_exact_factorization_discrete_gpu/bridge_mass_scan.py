"""Mass-only variants of the 20260916 full-grid Shin--Metiu TDSE run.

Run from the repository root. Only the subprocesses require CUDA. The legacy
name 'proton' always denotes the positively charged bridge coordinate q.
"""
from __future__ import annotations

import argparse
import json
import math
import shlex
import shutil
import subprocess
import sys

import numpy as np

from multi_component_exact_factorization.core import (
    AU_PER_FS, harmonic_density_sigma, normalized_gaussian,
)
from result_paths import dated_results_dir


# Proton: actual archived value. Positive muon: CODATA 2022 m_mu/m_e.
MASSES = {"proton": 1836.0, "muon": 206.7682827, "positron": 1.0}
KQ = 0.01285
Q0 = -4.0
LEFT = -9.5
QMIN, QMAX, NQ = -12.012, 11.988, 750
ARCHIVE = "multi_component_discrete_tdse_gpu.npz"
FIELDS = "tdse_exact_factorization_fields.npz"


def model_args(case):
    """Only --proton-mass varies. No fitted width or retuning of the trap."""
    return [
        "--interaction-model", "erf-shin-metiu", "--fixed-ion-separation", str(-2*LEFT),
        "--coupling-regime", "custom", "--erf-r-lx", "3.1", "--erf-r-qx", "5.0",
        "--erf-r-rx", "4.0", "--erf-r-qr", "1.0",
        "--heavy-trap-alpha", "0.03", "--heavy-trap-center", str(-LEFT),
        "--proton-mass", str(MASSES[case]), "--heavy-mass", "12000",
        "--q0", str(Q0), "--R0", "9.5", "--proton-momentum", "0",
        "--heavy-momentum", "0", "--proton-force-constant", str(KQ),
        "--heavy-force-constant", "0.06", "--electron-excitation", "1",
        "--x-min", "-22", "--x-max", "30", "--nx", "359",
        "--q-min", str(QMIN), "--q-max", str(QMAX), "--nq", str(NQ),
        "--R-min", "6", "--R-max", "13", "--nR", "350",
    ]


def initial_packet(case):
    """Cheap t=0 check; no 3D allocation. Refine on the SAME cell edges.

    Doubling nq without shifting the first sample hits the bare Coulomb pole.
    The refined midpoint grids are diagnostic only, never propagated.
    """
    sigma = harmonic_density_sigma(MASSES[case], KQ)
    dq = (QMAX-QMIN)/NQ
    energies = []
    for factor in (1, 2, 4):
        step = dq/factor
        q = QMIN + (step-dq)/2 + step*np.arange(NQ*factor)
        p = abs(normalized_gaussian(q, step, Q0, sigma))**2 * step
        if factor == 1:
            left = float(p[q < LEFT].sum())
            edge = float(p[:5].sum()+p[-5:].sum())
        energies.append(float(np.sum(p/abs(q-LEFT))))
    return dict(mass_q=MASSES[case], sigma_q=sigma, P_left=left, P_edge5=edge,
                left_repulsion_Ha=energies)


def schedule(case, pilot, half_dt, end_fs=None):
    """The two pilot clocks agree exactly, including the last frame."""
    dt = 0.0005 if case == "positron" else 0.025
    stride = {"proton": 400, "muon": 160, "positron": 400}[case]
    if pilot:
        stride = 200 if case == "positron" else 100
        end_fs = 4*stride*dt/AU_PER_FS
    if half_dt:
        dt /= 2
        stride *= 2
    steps = round(end_fs*AU_PER_FS/dt)
    if steps < 1:
        raise ValueError("Requested duration is shorter than half a step")
    return dt, stride, steps


def commands(case, dest, device, bo_states, clock):
    dt, stride, steps = clock
    common = ["--device", str(device), "--bo-link-kernel", "fused"]
    return [
        [sys.executable, "-m", f"{__package__}.propagate_tdse", *common,
         *model_args(case), "--outdir", str(dest),
         "--tdse-propagator", "spectral_split", "--bo-states", str(bo_states),
         "--bo-basis-cache-dir", "results/bo_basis_cache",
         "--tdse-nuclear-fft-mode", "joint", "--tdse-projection-R-block", "4",
         "--tdse-q-fft-R-block", "16", "--tdse-R-fft-x-block", "8",
         "--tdse-x-dst-R-block", "16", "--direct-geometry-R-block", "4",
         "--dt-au", str(dt), "--t-final-fs", str(steps*dt/AU_PER_FS),
         "--save-every", str(stride), "--progress-every", str(min(stride, 400)),
         "--check-every", "20", "--step-sleep-ms", "10"],
        [sys.executable, "-m", f"{__package__}.postprocess_tdse_ef",
         str(dest), *common, "--link-output", "nearest",
         "--channel-density-states", "2", "--no-tdpes-decomposition"],
    ]


def diagnostics(dest, case, clock, bo_states):
    """Read only small time series/marginals, not the full field movies."""
    dt, stride, steps = clock
    saved = np.arange(0, steps, stride)
    times = np.append(saved, steps)*dt/AU_PER_FS
    with np.load(dest/ARCHIVE) as z, np.load(dest/FIELDS) as fields:
        if (not z["propagation_completed"] or z["tdse_wavefunction_bo_truncated"]
                or z["bo_states_count"] != bo_states
                or str(fields["gauge"]) != "positive_density_marginals"):
            raise ValueError(f"Incomplete or unexpected TDSE/EF result: {dest}")
        for data in (z, fields):
            np.testing.assert_allclose(data["times_fs"], times, atol=1e-12, rtol=0)
        for name in ("q", "R"):
            np.testing.assert_array_equal(z[name], fields[name])
        marginals = {}
        for coord, key in (("q", "proton_density"), ("R", "heavy_density")):
            grid = z[coord]
            mass = z[key]*(grid[1]-grid[0])
            np.testing.assert_allclose(mass.sum(axis=1), 1., atol=1e-9, rtol=0)
            marginals[coord] = mass
        q = z["q"]
        sigma = harmonic_density_sigma(MASSES[case], KQ)
        initial = abs(normalized_gaussian(q, q[1]-q[0], Q0, sigma))**2
        np.testing.assert_allclose(z["proton_density"][0], initial, atol=1e-10, rtol=0)
        energy = z["energy"]
        result = dict(
            dt_au=dt, frames=len(times), last_fs=float(times[-1]),
            max_norm_error=float(np.max(abs(z["norm"]-1))),
            max_dE_Ha=float(np.max(abs(energy-energy[0]))),
            max_q_edge5=float(z["outer_probability_q"].max()),
            max_R_edge5=float(z["outer_probability_R"].max()),
            max_left=float(z["fixed_center_crossing_q_left"].max()),
            max_BO_loss=float(z["bo_truncation_loss"].max()),
            max_factorization_residual=float(fields["factorization_residual"].max()),
        )
    if not all(math.isfinite(value) for value in result.values()):
        raise ValueError(f"Nonfinite diagnostics: {dest}")
    return result, marginals


def pilot_comparison(coarse, fine):
    """Total variation of full-TDSE probability masses, not BO projections."""
    return {f"max_TV_{key}": float(.5*np.abs(coarse[key]-fine[key]).sum(axis=1).max())
            for key in ("q", "R")}


def run_case(args):
    pilot = args.mode == "pilot"
    case = args.case
    root = dated_results_dir(args.out)/case/args.mode
    info = initial_packet(case)
    print(case, info, flush=True)
    if case == "positron":
        print("WARNING: nonzero initial density at the bare left-ion pole; "
              "finite-grid diagnostic only. Check edge5 and grid sensitivity.", flush=True)
    if not args.dry_run:
        root.mkdir(parents=True, exist_ok=False)
    report = {"initial": info, "runs": {}}
    for fine in ((False, True) if pilot else (args.half_dt,)):
        name = "half_dt" if fine else "base"
        dest = root/name
        clock = schedule(case, pilot, fine, args.end_fs)
        dt, stride, steps = clock
        frames = math.ceil(steps/stride)+1
        # Upper planning allowance: coefficients + actions, joint + geometry,
        # EF maps + links + xq density, staging and BO cache on a cold start.
        tdse = NQ*350*(32*args.bo_states+24)
        fields = NQ*350*88+359*NQ*8
        # During NPZ creation, the stage and the archive coexist.
        peak = frames*(tdse+max(tdse, fields))
        reserve = math.ceil(peak*1.15/2**30+args.bo_states+2)
        print(f"{dest}: {steps} steps, {frames} frames, {dt:g} au, "
              f"{steps*dt/AU_PER_FS:.8g} fs; allow {reserve} GiB free", flush=True)
        if not args.dry_run and shutil.disk_usage(root).free < reserve*2**30:
            raise OSError(f"Need {reserve} GiB free before starting {dest}")
        for command in commands(case, dest, args.device, args.bo_states, clock):
            print(shlex.join(command), flush=True)
            if not args.dry_run:
                subprocess.run(command, check=True)
        if args.dry_run:
            continue
        summary, marginal = diagnostics(dest, case, clock, args.bo_states)
        report["runs"][name] = summary
        print(name, summary, flush=True)
        if pilot:
            if not fine:
                coarse = marginal
            else:
                report["comparison"] = pilot_comparison(coarse, marginal)
                print(report["comparison"], flush=True)
    if not args.dry_run:
        with (root/"diagnostics.json").open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
        print(f"Saved {root}/diagnostics.json; inspect before interpreting.", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("pilot", "run"))
    parser.add_argument("--case", choices=tuple(MASSES), required=True,
                        help="muon means positive muon; proton is an optional rerun")
    parser.add_argument("--out", required=True, help="new dated scan root")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--bo-states", type=int, default=2,
                        help="saved analysis channels, not a propagation cutoff")
    parser.add_argument("--end-fs", type=float, help="required for run")
    parser.add_argument("--half-dt", action="store_true", help="use finer pilot dt for run")
    parser.add_argument("--dry-run", action="store_true", help="no files or CUDA needed")
    parser.add_argument("--allow-pole-overlap", action="store_true",
                        help="explicitly acknowledge positron finite-grid limitation")
    args = parser.parse_args(argv)
    if not 2 <= args.bo_states <= 10 or args.device < 0:
        parser.error("use 2..10 BO analysis states and a nonnegative device index")
    if args.mode == "pilot":
        if args.end_fs is not None or args.half_dt:
            parser.error("pilot has two fixed clocks; use --end-fs/--half-dt with run")
    else:
        if not args.end_fs or not math.isfinite(args.end_fs) or args.end_fs <= 0:
            parser.error("run requires a finite positive --end-fs")
        if args.case == "positron" and not args.allow_pole_overlap and not args.dry_run:
            parser.error("review the positron pilot and bare pole before --allow-pole-overlap")
    run_case(args)


if __name__ == "__main__":
    main()
