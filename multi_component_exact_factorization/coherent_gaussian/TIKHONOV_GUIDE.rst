Grid-free full-tangent Tikhonov option (2026-11-12)
=================================================

Scope and preservation
----------------------

This is an opt-in ``--tangent-solver tikhonov`` mode of the existing complex-G
Gaussian branch. Default ``schur``, native TDSE/EL/POL, positive-density mixture
Gaussian propagation, checkpoints, and old result directories are preserved.
``--shape-regularization`` belongs to the old Schur solver. It is NOT added on
top of the new full-tangent mode. The new strength is ``--tikhonov eta``.

Each nuclear trajectory stores Gaussian parameters z[K] and electronic
coefficients d[Ne,K], not C[Ne,Nq]. With normalized coherent Gaussians,

    G_k(q) = sum_j d_kj g_j(q; z_j),
    Lambda(q) = sqrt(sum_k |G_k(q)|^2),   C_k(q) = G_k(q)/Lambda(q).

The quotient is meaningful on nonzero support. This is NOT the old positive
mixture |Lambda|^2=sum_j w_j N_j. Coherent Gaussian interference is retained.
K is unchanged by regularization: no Gaussian deletion, weight floor, C mask,
post-step norm reset or post-step energy reset is introduced.

What stays physical, and what is approximated
---------------------------------------------

The model Hamiltonian (couplings, DSE choice, masses, basis-derivative terms)
is not changed by this solver. Finite K and nonzero eta DO change the approximate
dynamics. Unresolved branches, relative phases, currents, entanglement and
high-energy tails can therefore be inaccurate. No information-preservation or
speed advantage is implied by removing the propagation grid.

Analytic Gaussian derivatives and Hamiltonian integrals are used for supported
PEN BO/diabatic models. CBO uses local pair quadrature and its convergence guard.
Plot points, independent Hermite reference states and a temporary coherent/Fock
metric expansion are NOT propagated q degrees of freedom. Reference states
are never used in the Gaussian RHS. Changing reference size changes diagnostics,
not the intended approximate propagation equation.

The pre-existing MCEF-local option uses an explicitly declared polynomial
surrogate of the molecular potential. It is not a globally exact replacement
of the original singular MCEF Hamiltonian. Real-electron CBO remains subject
to the existing quadrature preflight. This work does not remove those limits.

Equation implemented in regularized.py
--------------------------------------

Let B_c=|k>g_j and B_z=sum_k d_kj |k>a^dagger g_j. With normalized coherent
states the tangent coordinates v=(u,zdot) satisfy

    ddot_kj = u_kj + d_kj Re(z_j^* zdot_j).

Set n=<B|psi>, b=<B|H|psi>, E=<H>/norm. Remove the exactly known global phase
temporarily: v_phase=(-i E d,0). Solve for a CENTERED velocity v,

    min_v ||B v - [-i(H-E)psi + F_extra]||^2 + eta^2 ||v||^2.

eta is an absolute tangent-singular-value scale in dimensionless coherent
coordinates, not a physical cavity coupling. It penalizes parameter SPEED,
not the current values of the Gaussian parameters or coefficients. Scalar eta
is a declared parameter-space metric choice; it is not arbitrary-coordinate
invariant. Report sensitivity rather than prescribing one universal value.

Block square-root SVDs evaluate (B^dagger B + eta^2 I)^-1 without constructing
a dense (Ne*K+K)-column tangent matrix. Coefficient elimination leaves a K-column
positive residual factor with the eta terms retained; this is algebraically
the same full-tangent regularization, not a shape-only approximation. Small
singular values are not truncated. rtol is used for rank DIAGNOSTICS only.
All tangent columns remain present even when some Gaussians are empty or overlap.
The auxiliary analytic Fock recurrence is validated by an overlap-tail check.

Enforce the complex expectation constraint

    <psi|B v> = <psi|F_extra>.

Its real part preserves the source norm rate; its imaginary part preserves the
material phase expectation. For source-free H both are zero in the centered
frame. Then restore v_phase before converting u back to ddot. This ensures that
changing H to H+c I changes only the expected global phase, not Gaussian shape
motion. This centering is NOT an R-dependent rephasing of saved states; the
physical phase is restored in every RHS before propagation.

With --energy-constraint, additionally enforce

    2 Re <(H-E)psi|B v>/norm = 0.

The constraints are solved together through a small real Schur system, with
an explicit feasibility/residual check. There is no energy adjustment to the
saved state. Finite-time integration error can still produce energy drift.

For the full COMPLEX tangent, Hermitian ridge metric and both norm/phase
constraints, the source-free centered solve can already have zero energy rate
without the optional third constraint. In exact arithmetic its constrained
inverse on the complex norm-orthogonal subspace is Hermitian: Re[-i e^dagger
A e]=0. The explicit energy constraint is consequently often redundant here.
Do not infer an accuracy gain from enabling it; compare actual state errors.
This argument does NOT apply to the former real positive-amplitude projection
or to CTMQC sources/moving-H work. Report on/off and integration sensitivity.

This adapts regularized parametric least squares and rate constraints from
Feischl, Lasser, Lubich & Nick, arXiv:2403.19234, sections 2 and 7:
https://arxiv.org/html/2403.19234v3
It is a new declared approximation to our complex Gaussian dynamics, not a
proof that the original Lambda-only propagation is now stable or equivalent.

Moving nuclei and CTMQC
----------------------

``compare`` supports the same opt-in tangent solver in both legacy and optimized
Gaussian-POL adapters. R and P_R continue to evolve at every RHS. Existing POL
force, quantum-momentum, integrated-force histories and finite-Fock CT source
are retained. No trajectory is frozen and no new force closure is invented.

DO NOT impose zero internal energy change on CTMQC/driven sources. The solver
rejects ``conserve=True`` with ``extra_rate``. Moving-CTMQC comparisons retain
the source norm/phase rate and measure energy drift; they do NOT claim exact
total-energy conservation. Full-system energy conservation would require a
matched force/source reformulation and is not supplied by this option.

Temporary finite-Fock POL projection, diagonalization and histories still cost
time and require nf convergence. Removing the propagated q grid alone does
not establish EL < Gaussian < POL in runtime or accuracy.

Reproducible commands (fresh outputs)
-------------------------------------

Run from the repository root; activate the existing MCEF environment::

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
    python -m unittest discover -s tests -p 'test_coherent_gaussian*.py' -b

Fixed-R, unchanged PEN Hamiltonian; both energy constraint and full Tikhonov::

    python -m multi_component_exact_factorization.coherent_gaussian.experiment \
      --system pen-na --basis bo --components 4 \
      --tangent-solver tikhonov --tikhonov 1e-4 --energy-constraint \
      --end-fs 10 --every-fs 0.5 --nf-reference 32 --movies \
      --out results/20261112/tikhonov_server/fixed_pen_na_K4

K/eta sensitivity, NA and Rabi, plus legacy baseline, with PNG/PDF/MP4::

    python -m multi_component_exact_factorization.coherent_gaussian.regularization_audit \
      --out results/20261112/tikhonov_server/fixedR_audit \
      --end-fs 10 --every-fs 0.5 --components 4 8 \
      --tikhonov 1e-3 1e-4 --with-legacy --movies

Moving-nucleus CTMQC PILOT (no false internal-energy constraint)::

    python -m multi_component_exact_factorization.coherent_gaussian.compare \
      --out results/20261112/tikhonov_server/moving_pen_na_pilot \
      --model nonadiabatic --resonance on --ntraj 4 --nf 16 --nr 128 \
      --K 4 --end-fs 10 --every-fs 0.5 --methods gaussian qd el pol \
      --tangent-solver tikhonov --tikhonov 1e-4 --movies

Native EL/POL/QD do not receive the new solver. Increase ntraj/nf/time only
after inspecting failures, populations, photon number, norm and energy error.
These commands do not constitute convergence certification.

Use ``--model rabi`` and a NEW outdir for the second moving benchmark. This
driver has no propagation-resume switch; do not point it at old checkpoints.
Only re-rendering may reuse the derived-media directory. A longer 40 fs moving
run is an experiment, not a demonstrated guarantee of this pilot.

Cost audit on the actual server, including K dependence::

    python -m multi_component_exact_factorization.coherent_gaussian.benchmark \
      --out results/20261112/tikhonov_server/cost/initial_rhs.json \
      --ntraj 4 --nf 16 --components 1 2 4 8 --repeats 20 \
      --tangent-solvers schur tikhonov --tikhonov 1e-4 --plot

This writes JSON and PNG/PDF. It measures initial-state RHS cost, including
the retained POL force/source work, not whole-run cost or accuracy. The native
baseline is this repository's Python implementation, not authors' Fortran.
Whole-run timings must be read separately from each method's summary.json.

Outputs and diagnostics
-----------------------

Each fixed-R case writes config.json, metrics.json, summary.json, states.npz,
compact checkpoint.npz and plots/conditional_summary.pdf, PNG snapshots and
conditional_dynamics.mp4 when requested. Existing plotting filenames are kept.
The audit root contains audit_config.json, audit_report.json and
regularization_summary.{png,pdf}. Failed cases remain explicitly FAILED.
Per-model summaries have ``_nonadiabatic`` and ``_rabi`` filename suffixes.

Rate diagnostics include eta, tangent rank/size, condition upper bound,
regularization penalty, norm/energy rates and constraint residual. Complex-state
L2 error, density L1 error, S1 population and photon number are compared with an
independent Hermite reference. Energy conservation is not an accuracy test.

The existing fixed-case renderer saves conditional_00000.png etc. and
conditional_summary.pdf (not a separate conditional_summary.png). To redraw
only the audit summary after changing style, without any propagation::

    python -m multi_component_exact_factorization.coherent_gaussian.regularization_audit \
      --out results/20261112/tikhonov_server/fixedR_audit --render-only

Movies and timing receipts
-------------------------

``compare`` prints saved physical time, RHS count (Gaussian), accumulated
propagation seconds and wall time while running. Per-method ``summary.json``
separates setup, propagation, diagnostics and save costs. The CPU times refer
to the current Python process. Fixed-R ``summary.json`` separates reference
setup and integrator-step work; remaining run wall includes diagnostics and
checkpoints. Neither driver silently counts rendering as propagation.

Moving snapshots and movies are written to::

    plots/moving_gaussian/moving_00000.png
    plots/moving_gaussian/moving_summary.pdf
    plots/moving_gaussian/moving_dynamics.mp4
    plots/moving_gaussian/media_manifest.json
    plots/moving_gaussian/render_cost.json

PNG snapshots use the closest saved frames every 5 fs and at the final time.
The movie uses every saved Gaussian frame, fixed figure/axis sizes and a
persistent trajectory index. It shows conditional bridge density, conditional
BO population, moving nuclear paths, photon number, ensemble S1 population
and energy drift. No unavailable exact outer MCEF scalar is invented. In small
EL ensembles the classical Wigner photon-number estimator may be negative;
the line is not clipped or interpreted as a quantum negative occupation.

The fixed-R renderer also writes ``plots/render_cost.json`` separating
preparation, snapshots and movie wall time. It includes output file sizes.
Rendering reconstructs q values only AFTER propagation, from compact z,d.

Re-render a saved fixed-R OR moving case without any propagation::

    python -m multi_component_exact_factorization.coherent_gaussian.render \
      --run results/20261112/tikhonov_server/moving_pen_na_pilot --movies

An absent ffmpeg leaves PNG/PDF and a clear ``movie_unavailable.txt``. Missing
Gaussian states in an EL/POL-only comparison skip Gaussian media explicitly.
