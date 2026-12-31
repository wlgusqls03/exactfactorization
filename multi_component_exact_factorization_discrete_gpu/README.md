# Discrete MCEF CUDA solver

## Bridge 질량 비교 (loki, 20260916 full-grid TDSE 기준)

기준은 `results/20260916/erf_fullgrid_BOcurvature_compact_qR_analysisBO2_100fs`의
`propagation.log`와 NPZ의 `args`다. 원본 없이도 아래 두 계산을 실행할 수 있다.
양성자 기준은 다시 돌릴 필요가 없다. 기존의 `proton_mass`, `proton_density`
이름은 모든 경우에 양전하 bridge **q**를 뜻한다. 실제 입자의 소멸·붕괴 등을
추가하는 모델이 아니라 동일한 1D 퍼텐셜 안에서 질량만 바꾸는 비교다.

| case | m_q / m_e | 초기 밀도 표준편차 (a0) | pilot dt, dt/2 (a.u.) | pilot 시간 (fs) |
|---|---:|---:|---|---:|
| proton | 1836 (기존값) | 0.320842 | 0.025, 0.0125 | 0.24189 |
| muon (μ+) | [206.7682827](https://physics.nist.gov/cuu/pdf/all.pdf#page=3) | 0.553845 | 0.025, 0.0125 | 0.24189 |
| positron (e+) | 1 | 2.100193 | 0.0005, 0.00025 | 0.00968 |

초기 전자 BO index 1, q0=-4, R0=9.5, 두 초기 운동량 0, M_R=12000,
heavy trap 0.03(R-9.5)², 격자 359×750×350, erf 범위는 동일하다.
초기화용 k_q=0.01285를 유지하므로 σ_q=(4 m_q k_q)^(-1/4)가 바뀐다.
이 k_q는 시간 전파 퍼텐셜에 추가하는 스프링이 아니다.
시간 간격·저장 주기는 수치 설정이다. BO 2개는 초기화·저장 분석용이며
전파는 full Ψ(x,q,R)이다. 전자 BO 캐시는 같은 격자와 퍼텐셜이면 재사용한다.

저장소 루트, MCEF 환경에서 할당받은 GPU 하나만 사용한다. 예시는 물리 GPU 0.
스케줄러가 이미 CUDA_VISIBLE_DEVICES를 지정했다면 해당 export는 생략한다.
기존 검증이 PASS일 때만 다음 단계로 진행한다.

```bash
nvidia-smi
df -h .
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
scan=multi_component_exact_factorization_discrete_gpu.bridge_mass_scan
mass_out=results/20261231/bridge_mass_v1
python -m multi_component_exact_factorization_discrete_gpu.validate --device 0
python -m "$scan" pilot --case muon --out "$mass_out"
python -m "$scan" pilot --case positron --out "$mass_out"
```

두 pilot은 순차 실행한다. 각각 같은 5개 시각을 두 dt로 계산하고 자동으로
positive-gauge EF 필드를 생성한다. `--dry-run`은 CUDA나 파일 생성 없이 명령과
여유 공간 추정치를 보여준다. 기존 폴더가 있으면 중단한다. 재시도 시 v2 등 새 이름을 쓴다.
각 `<case>/pilot/diagnostics.json`에서 max_dE_Ha, max_q_edge5, max_R_edge5,
max_left (q < -9.5 확률), max_BO_loss, max_factorization_residual을 비교한다.
max_TV_q, max_TV_R은 두 시간 간격의 전체 TDSE 주변분포 간 총변동거리
(½∑|ΔP|)의 시각별 최댓값이다. norm만으로 수렴을 판정하지 않는다.

양뮤온의 pilot 결과를 검토한 뒤, 예를 들어 20 fs를 새로 전파하려면:

```bash
python -m "$scan" run --case muon --end-fs 20 --out "$mass_out"
```

각 `<case>/{pilot,run}/{base,half_dt}/`에 `propagation.log`,
`multi_component_discrete_tdse_gpu.npz`, `tdse_exact_factorization_fields.npz`가
저장된다. run은 처음부터 선택한 dt 하나만 실행한다(기본 base, `--half-dt`로 변경).
BO 누락이 크면 새 out에서 `--bo-states 4` 등으로 비교한다. 기존 NPZ만으로
추가 채널을 복원할 수 없다. 필요하면 완료한 폴더에 아래처럼 별도 렌더링한다.

```bash
python -m multi_component_exact_factorization.render_final_visualizations \
  "$mass_out/muon/run/base" --only joint vector current curvature \
  --format mp4 --max-frames 208 --snapshot-count 6
```

**양전자는 유한 격자 진단용이다.** 기존 Gaussian에서 이미 q < −9.5 확률은
약 0.00435이다. 밀도가 0이 아닌 위치에 bare 1/|q+9.5|가 있어 연속체에서
이 초기 상태의 반발 에너지 적분은 로그 발산한다. 초기 left_repulsion_Ha는
같은 셀 경계의 750/1500/3000점 중점 구적값이다(전파 격자는 그대로 750점).
주기 경계와 격자 의존성을 반드시 구분한다. 양전자 run에는 별도
`--allow-pole-overlap`이 필요하다. 이 옵션은 경고 확인일 뿐 문제를 제거하지
않는다. 퍼텐셜 완화, 초기 파동함수 절단, 격자 변경 등은 자동 적용하지 않는다.

## Direct-wavefunction geometry at saved TDSE frames

Both `bo_rk4` and `spectral_split` now default to computing direct-derivative
diagnostics at `--save-every` frames (including initial/final frames), not at
every integrator substep. No overlap S or difference of energy components is
used. The coherent Psi is normalized to Phi(x|q,R) and Gamma(x,q|R) in the
positive-density gauge; derivatives use periodic central five-point first
derivatives in q/R. This does not change either propagation Hamiltonian.

The propagation NPZ contains:

| Key | Meaning |
|---|---|
| `direct_geo1_q` | squared orthogonal q derivative of Phi / (2 m_p) |
| `direct_geo1_R` | squared orthogonal R derivative of Phi / (2 M) |
| `direct_geo2_R` | squared orthogonal R derivative of Gamma / (2 M), integrated over x,q |
| `direct_internal_q_kinetic` | integral over x,q of abs(d_q Gamma)^2 / (2 m_p); **not** a pure metric |

The orthogonal derivative is `du-u*<u|du>`: projection is part of the
geometric definition, not adjustment to force an energy sum to close.
Undefined conditional states/stencils at exact numerical nodes remain NaN.
No density display mask or energy-reference subtraction is applied.

BO RK4 reconstructs the coherent wavefunction with the coordinate-dependent
BO states, so basis derivatives are included. Spectral propagation uses the
full current wavefunction, not its truncated BO analysis projection. Geometry
diagnostics still use the documented central-five derivative in both modes.

These **new independent diagnostics** do not silently replace existing
`tdpes*_geo_*`, GD, or total definitions in the EF postprocessor/plots. In
particular no new total is defined by summing these diagnostics. The existing
native/link decomposition remains available for comparison. The internal-q
contribution at level 2 must not be called a pure geometry merely by subtracting
the BO energy from a scalar.

`--direct-geometry-R-block 8` bounds temporary CPU memory; small R halos include
periodic neighbors. Additional disk staging is about 3.49 GiB for 415 frames
on a 1250 x 450 nuclear grid, plus space for final compressed output. Staging
is removed only after successful NPZ writing; it remains recoverable on failure.
Use a new outdir for a new run. Recorded `direct_geometry_seconds` measures the
extra saving cost; no performance equivalence is promised.
`--no-save-direct-geometry` explicitly disables this new diagnostic.

Harmonic confinement is now an explicit external term by default. **TDPES1/2
exclude that term; effective TDPES1/2 include it.** No propagation flag changes
are required. The total TDSE Hamiltonian, initial state and overlap cache remain
the same. GPU BO energies are internal, and the external array is added once
to the full TDSE action / heavy MCEF equation. Cache/archive BO energies retain
their historical full-energy storage convention, tagged explicitly; report
loaders convert them without re-diagonalization. New scalar archives and EF
caches are marked `energy_convention=external_harmonic_v1`.

Existing untagged EF caches are separated on read; do not manually subtract the
trap a second time. To render the new comparison from an existing result:

```bash
python -m multi_component_exact_factorization.render_final_visualizations RUN \
  --only external --format mp4 --snapshot-count 8 --max-frames 240
```

Before a new long GPU run after updating, run `python -m
multi_component_exact_factorization_discrete_gpu.validate --device 0` on the
CUDA host. This checks CPU/GPU actions, factorized recombination and checkpoints.

This is the production implementation of the spatially discrete,
time-continuous MCEF equations for the same extended 1D Shin--Metiu model as
the existing solver.

It reuses the immutable Born--Huang cache and fused overlap-link CUDA kernel.
Per RHS evaluation it performs one q transport and one R transport.  It does
not evaluate logarithmic derivatives and does not apply the old weighted
product-rule projection.

The only tail regularization is the probability-budget flat-top generalized
inverse `W/F` and `W/chi`.  A product-preserving horizontal tangent cleanup and
support-aware PNC retraction control floating-point/RK constraint drift.

The CUDA RHS is arranged around exactly two fused BO-neighbor transport
launches (q and R) per evaluation.  It does not upload the unused full
`V(x,q,R)` tensor to the GPU.  Expensive temporal-consistency diagnostics are
computed only on saved steps.

## Validation

First compare the complete CUDA RHS (both reference and fused overlap-link
kernels) with the NumPy discrete algebra on a small physical Shin--Metiu grid:

```bash
CUDA_VISIBLE_DEVICES=0 python -m \
  multi_component_exact_factorization_discrete_gpu.validate \
  --device 0
```

This checks `dC`, `dLambda`, `dChi`, both discrete scalars, exact marginal
nodes, and the recombination identity.  It must finish with `PASS`.

## Short production smoke run

The following uses the same extended 1D Shin--Metiu system and BO10 cache as
the current continuum-derived calculation:

```bash
CUDA_VISIBLE_DEVICES=0 python -m \
  multi_component_exact_factorization_discrete_gpu.propagate \
  --device 0 \
  --bo-states 10 \
  --bo-link-kernel fused \
  --bo-basis-cache-dir results/bo_basis_cache \
  --flat-top-budget-phi 1e-10 \
  --flat-top-budget-lam 1e-10 \
  --flat-top-transition-decades 3 \
  --deep-tail-zero-threshold 1e-12 \
  --fixed-ion-separation 19 \
  --coupling-regime strong \
  --erf-r-qr 4.5 \
  --heavy-trap-alpha 0.05 \
  --proton-force-constant 0.19245621776826924 \
  --heavy-force-constant 0.19168954579929773 \
  --electron-excitation 1 \
  --nx 300 --nq 600 --nR 800 \
  --dt-au 0.025 \
  --t-final-fs 0.1 \
  --save-every 20 \
  --progress-every 50 \
  --check-every 5 \
  --step-sleep-ms 0 \
  --verbose-diagnostics \
  --no-render-after \
  --outdir results/discrete_mcef_bh10_01fs
```

The default physical interaction is now the strong-coupling erf Shin--Metiu
form.  `L=19` fixes the sole fixed ion at `X_L=-L/2=-9.5` and the moving-heavy
trap at `R_c=+L/2=+9.5`; there is no right fixed ion.  The current numerical
boxes remain the electronic Dirichlet box `x in (-22,22)` and periodic nuclear
grids `q in [-12,12)`, `R in [2,18)`.  These box sizes are existing project
settings, not values claimed from the cited paper.

The paper strong-coupling ranges are `R_lx=3.1`, `R_qx=5.0`, and `R_Rx=4.0`
bohr.  Both the added moving-proton/heavy range `R_qR` and the harmonic
coefficient `alpha` are model choices absent from that original one-moving-ion
Hamiltonian, so every production run must explicitly pass `--erf-r-qr` and
`--heavy-trap-alpha`.  The example values `4.5` and `0.05` above are smoke-test
placeholders, not literature values.  Choose `alpha=M_R*omega^2/2` for the
intended heavy bond and converge `R_qR` physically.

`--coupling-regime weak` selects the second published set
`(R_lx,R_qx,R_Rx)=(2.9,3.8,5.5) a0`.  Any explicitly supplied
`--erf-r-lx`, `--erf-r-qx`, or `--erf-r-rx` overrides only that member of the
selected preset.  Use `--coupling-regime custom` with all three options for a
fully independent scan.  The resolved values are archived and enter the BO
cache fingerprint, so distinct Hamiltonians cannot silently share a cache.

The two `--*-force-constant` options are initial-state parameters rather than
electronic coupling ranges: they set the density width
`sigma=(4 M k)^(-1/4)` and do not alter a BO surface.  Mapping the original
paper Gaussian to the present proton coordinate gives
`--q0 -4 --proton-force-constant 0.004424019607843137` for `m_p=1836`.
There is no corresponding literature `R_qR`, `alpha`, or moving-heavy width.
`R_qR` and `alpha` are nuclear-only, x-independent terms: they change the
common BO-surface landscape and nuclear force, but shift every electronic
surface equally at fixed `(q,R)` and therefore do not change the electronic
gap or eigenvectors there.

Method/parameter reference: Agostini et al., *Mixed quantum-classical
dynamics on the exact time-dependent potential energy surface: a fresh look
at non-adiabatic processes*,
https://www-old.mpi-halle.mpg.de/mpi/publi/pdf/11752_13.pdf .  The paper reports
the interaction ranges and `dt=0.1 au`; it does not specify the numerical box
used here, so the existing project grids remain a separate convergence choice.

For a thermally constrained GPU, add (for example)
`--step-sleep-ms 20`.  A positive value synchronizes the active CUDA stream
after every completed step and then sleeps for the requested duration, so the
pause is real GPU idle time rather than merely a delay in host-side kernel
submission.  It changes neither the equations nor `dt`; it only increases
wall time.  The default is zero and preserves the original asynchronous fast
path.  The archive records `step_sleep_ms`, `throttle_sleep_seconds`, and
`throttled_steps`.

## Atomic checkpoint and exact state resume

Long calculations can keep one bounded, uncompressed state checkpoint:

```bash
--checkpoint-every 5000
```

The default path is
`RUN_FOLDER/discrete_mcef_checkpoint.npz`. Each write first creates and
`fsync`s a sibling temporary file and then atomically replaces the preceding
checkpoint. Thus an OOM kill, lost login session, or full filesystem during a
new write leaves the previous completed-step checkpoint intact. The file
contains only complex128 `C`, `Lambda`, and `chi`, their completed global step,
and a strict compatibility fingerprint. It does not change the RHS, RK4, PNC
retraction, mask, time step, or floating-point precision.

Resume with the same physical/numerical options and a final time later than
the checkpoint time:

```bash
python -m multi_component_exact_factorization_discrete_gpu.propagate \
  ...same model/grid/BO/mask/dt options... \
  --t-final-fs 50 \
  --checkpoint-every 5000 \
  --resume-from results/20260814/RUN/discrete_mcef_checkpoint.npz \
  --outdir results/20260814/RUN
```

The BO cache key, BO count/kernel, grids, masses, `dt`, masks and PNC-tail
threshold are compared before a state is uploaded to CUDA. Any mismatch is
rejected instead of silently changing the calculation. Host round trips of
complex128 state arrays are bit preserving. `SIGHUP` and `SIGTERM` request a
safe stop after the active RK4 step; `SIGKILL` and OOM cannot be caught, so the
most recent periodic atomic checkpoint is the recovery point.

A resumed result archive begins at the checkpoint time and records
`segment_start_step`/`segment_start_time_fs`; the checkpoint intentionally
does not duplicate the many-GiB trajectory history. It preserves exact future
dynamics, while frames before an ungraceful crash are available only if an
earlier partial/final trajectory archive was successfully written.
Checkpoint overhead and write count are printed and stored as
`checkpoint_seconds` and `checkpoint_writes`. An interval of 5000 steps is
normally a very small wall-time cost because only one state file is replaced.

## Full-grid spectral TDSE reference

The default `propagate_tdse` path evolves the untruncated full wavefunction
`Psi(x,q,R)`, not `Y_j(q,R)`.  It applies the time-reversible second-order
Feit--Fleck--Steiger/Strang product

`exp(-i V dt/2) exp[-i(T_x+T_q+T_R)dt] exp(-i V dt/2)`.

`T_x` is diagonal in the DST-I sine basis of the existing electronic
hard-wall interior grid; `T_q,T_R` are diagonal in FFT bases of the existing
periodic endpoint-free grids.  Thus the TDSE uses continuum spectral kinetic
eigenvalues and no five-point stencil.  The continuous/discrete coupled MCEF
solvers deliberately retain their existing five-point/RK implementations.

The optimized spectral path preserves the same product exactly while reducing
GPU traffic.  Because `T_q` and `T_R` commute, their phases are applied in one
blocked two-dimensional FFT (`--tdse-nuclear-fft-mode joint`).  Consecutive
ending/starting half potential kicks are evaluated as one full kick between
saved physical frames.  Saved-frame `H Psi` and Parseval energy components
share the same transformed blocks.  These optimizations retain complex128,
the same grid, and second-order Strang mathematics.  For controlled fallback
tests use `--tdse-nuclear-fft-mode separate` and
`--no-tdse-merge-potential-kicks`.

The requested BO states are used only to create the initial local BO state and
to project saved frames into the compact archive expected by the existing
positive-density-gauge postprocessor.  They do not truncate TDSE propagation.
The initialization/analysis basis intentionally remains the shared
Dirichlet five-point BO basis: this makes the initial full wavefunction
identical to the coupled MCEF runs.  From the first time step onward the TDSE
Hamiltonian action is entirely spectral.  Thus increasing the analysis BO
count changes only the saved projection and reconstructed EF fields, not the
propagated full-grid trajectory.
Each archive reports `bo_truncation_loss`; it must remain converged as the
analysis BO count is increased.  `--tdse-propagator bo_rk4` retains the old
BO-link/RK4 reference for controlled legacy comparisons.

For example, the preserved finite five-point BO-link TDSE is selected with:

```bash
python -m multi_component_exact_factorization_discrete_gpu.propagate_tdse \
  --tdse-propagator bo_rk4 \
  --bo-link-kernel fused \
  --bo-states 10 \
  --dt-au 0.025 \
  ...
```

Run a short smoke test first:

```bash
CUDA_VISIBLE_DEVICES=1 python -m \
  multi_component_exact_factorization_discrete_gpu.propagate_tdse \
  --device 0 \
  --bo-states 10 \
  --bo-link-kernel fused \
  --bo-basis-cache-dir results/bo_basis_cache \
  --fixed-ion-separation 19 \
  --erf-r-lx 3.1 --erf-r-qx 5.0 --erf-r-rx 4.0 \
  --erf-r-qr 4.5 \
  --heavy-trap-alpha 0.05 \
  --electron-excitation 1 \
  --nx 300 --nq 600 --nR 800 \
  --dt-au 0.1 \
  --t-final-fs 0.1 \
  --save-every 20 \
  --progress-every 50 \
  --check-every 5 \
  --outdir results/discrete_tdse_bh10_01fs
```

After validation, a thermally constrained 50 fs run can use:

```bash
CUDA_VISIBLE_DEVICES=1 python -m \
  multi_component_exact_factorization_discrete_gpu.propagate_tdse \
  --device 0 \
  --bo-states 10 \
  --bo-link-kernel fused \
  --bo-basis-cache-dir results/bo_basis_cache \
  --fixed-ion-separation 19 \
  --erf-r-lx 3.1 --erf-r-qx 5.0 --erf-r-rx 4.0 \
  --erf-r-qr 4.5 \
  --heavy-trap-alpha 0.05 \
  --electron-excitation 1 \
  --nx 300 --nq 600 --nR 800 \
  --dt-au 0.1 \
  --t-final-fs 50.0 \
  --save-every 200 \
  --progress-every 1000 \
  --check-every 20 \
  --step-sleep-ms 20 \
  --outdir results/discrete_tdse_bh10_50fs
```

One saved BO10 `(600,800)` complex128 analysis frame is about 73.2 MiB.
The archive stores both `<BO|Psi>` and the exact instantaneous
`<BO|H_spectral Psi>` required by positive-density-gauge scalar potentials,
so the two large members total about 146.5 MiB per frame. `--save-every 200`
at `dt=0.1 au` stores about 105 frames (roughly 15 GiB before compression)
over 50 fs. Disk-backed staging arrays prevent these
frames from accumulating in host RAM; final NPZ creation temporarily needs
space for both staging and compressed archive. Choose a TDSE save interval that is an
integer multiple of the MCEF save interval so every TDSE frame has an exact
MCEF counterpart.

Compare the trajectories without reconstructing the electronic x grid:

```bash
python -m multi_component_exact_factorization_discrete_gpu.compare_tdse \
  results/$(date +%Y%m%d)/discrete_tdse_bh10_50fs \
  results/$(date +%Y%m%d)/discrete_mcef_bh10_50fs \
  --tempdir results/tdse_compare_tmp \
  --progress-every 5
```

For multi-tens-of-GiB archives, avoid the extraction workspace with:

```bash
python -m multi_component_exact_factorization_discrete_gpu.compare_tdse \
  TDSE_RUN MCEF_RUN \
  --low-disk \
  --progress-every 5
```

`--low-disk` sequentially decompresses each NPY member inside both NPZ files
and retains only one common-time TDSE/MCEF frame pair in RAM. It needs no
large temporary directory (roughly two coefficient frames plus factors in
RAM), and computes the same fidelity, normalized density L1 errors, BO
population errors and norms as the extraction/mmap path. The two paths are
tested for bitwise-identical comparison arrays on the same archives. It can
be slower than mmap extraction because decompression is sequential, but does
not change any metric or trajectory data.

The comparison saves `tdse_mcef_comparison.npz` beside the MCEF archive and
reports coefficient-space fidelity, joint/proton/heavy density L1 errors,
BO-population differences and both norms.  Temporary extracted arrays are
removed automatically, but `--tempdir` must have enough free space for the
required uncompressed archive members.

## Standalone TDSE figures, movies and reconstructed exact fields

The TDSE archive has its own report; it is not overlaid with an MCEF run.
The standard renderer deliberately skips the very large
`tdse_coefficients` member and reads only the saved reduced densities,
populations, energy and reliability diagnostics:

```bash
python -m multi_component_exact_factorization.render_all \
  results/YYYYMMDD/expanded_tdse_bh10_50fs \
  --format mp4 \
  --fps 12 \
  --max-frames 240 \
  --dpi 180 \
  --animation-dpi 110 \
  --marginal-ymax 1.5 \
  --marginal-xmax 12 \
  --no-3d
```

This creates raw proton/heavy marginal figures, fixed-scale q-R joint-density
snapshots, BO populations and sampled BO energies, numerical reliability and
`tdse_dynamics_overview.mp4`. When an electron marginal is available it also
creates `particle_marginals_fixed_scale.mp4`, with electron, proton and heavy
density on the same `[-12,12]` position window and `0..1.5` density window.
Those are plotting windows only: values outside them are not modified.
Densities and populations are neither smoothed
nor peak-normalized; animation axes and the joint-density color maximum are
fixed over the complete trajectory.

The two nested TDPES and vector potentials are not primary TDSE variables.
Reconstruct them once from the saved full coefficient trajectory on a GPU:

```bash
CUDA_VISIBLE_DEVICES=0 python -m \
  multi_component_exact_factorization_discrete_gpu.postprocess_tdse_ef \
  results/YYYYMMDD/expanded_tdse_bh10_50fs \
  --device 0 \
  --bo-link-kernel fused \
  --link-output full \
  --overwrite \
  --progress-every 5
```

The postprocessor sequentially decompresses one `Y_j(q,R)` frame and
factorizes it in the unchanged positive-density gauge.  New spectral archives
also stream the saved exact projection `<BO|H_spectral Psi>`; this supplies
`dY/dt=-i<BO|H_spectral Psi>` without a finite difference across saved frames.
The conditional electronic energy is evaluated with the DST-I kinetic and the
conditional proton kinetic with an FFT after reconstructing the electronic
grid in bounded R blocks.  Thus neither scalar silently falls back to the
five-point BO Hamiltonian. Legacy BO-RK4 archives still reconstruct their own
instantaneous BO-link action as before.
It saves `tdse_exact_factorization_fields.npz` beside the TDSE archive with

- the two scalar/TDPES fields `epsilon_1(q,R)` and `epsilon_2(R)`;
- the gauge-invariant pieces `epsilon_1_gi(q,R)` and `epsilon_2_gi(R)`;
  gauge-dependent pieces are recovered as `epsilon_total-epsilon_gi`;
- the first vector potential's q/R components `a(q,R)` and `b(q,R)`;
- the second vector potential `alpha(R)`;
- native forward overlap links `S^Phi_q`, `S^Phi_R`, and `S^Gamma_R`.
  `--link-output nearest` stores the `+1` links, while `full` also stores the
  `+2` links used by the five-point stencil; backward links follow exactly by
  shifted conjugate transpose;
- exact factorization and imaginary-scalar residual audits.
- the exact electron marginal reconstructed from the BO coefficients and
  cached electronic states.
- the coherent electron--proton reduced density
  `electron_proton_density(x,q)=int dR |Psi(x,q,R)|^2`, reconstructed before
  squaring so all BO cross terms are retained.
- the first two physical BO-channel joint densities by default,
  `bo_channel_density_qR[j]=rho_qR*|C_j|^2=|Y_j|^2`. These retain physical
  nuclear support, unlike a bare conditional `|C_j|^2`; select the count with
  `--channel-density-states` or disable them with value zero.
- `epsilon_1_wbo=sum_j |C_j|^2 E_j_BO`, stored separately from the native GI
  scalar so spectral and finite-grid archives have an unambiguous weighted-BO
  diagnostic.
- for a BO-RK4 archive, twelve raw positive-density-gauge decomposition fields:
  `tdpes{1,2}_{total,wbo_0,wbo_excited,gd,geo_q,geo_R}`.  Each stored total is
  checked before writing against the exact sum of its other five stored
  fields.  With a two-state propagation, `wbo_excited` is exactly the single
  first-excited contribution.  Spectral-split archives intentionally omit
  this finite-BO six-term decomposition because their propagated electronic
  Hamiltonian is not the cached finite-grid BO eigenproblem.

Electronic reduced-density reconstruction is exact but expensive because every
saved frame must stream the large cached BO eigenstate tensor. The electron
marginal and electron--proton density are accumulated in the same blockwise
pass. Use `--no-electron-density` and/or `--no-electron-proton-density` when the
corresponding visualization is not needed. New TDSE propagation archives save
the electron marginal at each output frame by default; use
`--no-bo-save-electron-density` to opt out.

Two additional analysis products can be rendered independently after this
cache has been refreshed:

```bash
python -m multi_component_exact_factorization.render_final_visualizations \
  results/YYYYMMDD/RUN_NAME \
  --only bo3d tdpes1 \
  --surface-count 2 \
  --format mp4 --fps 12 --max-frames 240 \
  --snapshot-count 8 --dpi 180 --animation-dpi 110
```

`bo3d` places the physical `rho_0` and `rho_1` channel packets above the two
fixed two-dimensional BOPES. Its vertical packet lift is visual only and is
fixed over the trajectory; neither density nor energy is altered in storage.
`tdpes1` and `tdpes2` each give a six-panel positive-density-gauge origin
audit: total, ground-BO, excited-BO sector, GD, q geometry and R geometry.
For a refreshed BO-RK4 EF cache the renderer reads these stored arrays and
does no plot-time physical reconstruction.  The same stored geometry arrays
also feed the standalone logarithmic geometry diagnostic.  Legacy caches
retain a compatibility reconstruction path and should be regenerated before
quantitative use.

BO/TDPES/vector/current/nested/velocity products use one occupied-support
threshold (default `--analysis-focus-floor 1e-3`, or 0.1% of each frame's
peak).  The threshold controls only visible masks, moving coordinate windows,
arrow support and robust display limits; it never clips, smooths or rescales
the archived physics arrays.  This default retains weaker branches than the
former 1% window while rejecting empty-tail ratio noise.  Pass `1e-2` to make
a direct legacy 1% comparison.  TDPES movies and snapshots use one shared
energy colorbar for all six panels.

Run the standard renderer again.  It automatically finds this field cache
and creates complete `report/positive_gauge/` and
`report/zero_potential_gauge/` trees.  The latter uses the native links to
impose q- and R-axial gauges with `a=0` and `alpha=0` on ordinary forward
bonds; a possible PBC Wilson-loop phase remains only on the closing seam.
Mechanical momenta, currents and native bond drives remain gauge invariant.
Each tree additionally contains
`05_tdse_exact_factorization_fields.png`,
`06_tdse_transport_and_drive.png`,
`07_tdse_discrete_link_geometry.png`,
`08_tdse_joint_density_relative_log.png`,
`tdse_exact_factorization_fields.mp4`, and
`tdse_all_exact_potentials.mp4` (six outer panels containing
`epsilon_1`, `a`, `b`, overlaid `epsilon_2`/`alpha`, the q/R magnitude and
phase of `S^Phi`, and the magnitude/phase of `S^Gamma`), and
`tdse_transport_and_drive.mp4`.  It also creates the shape-only
`tdse_joint_density_relative_log.mp4` and
`particle_marginals_relative_log.mp4`; these divide each frame by its own
peak for display and retain the absolute linear-density figures unchanged.
The new `11_tdse_tdpes_gi_gd_decomposition.png` and
`tdse_tdpes_gi_gd_decomposition.mp4` contain total/GI/GD first-level TDPES
maps and total/GI/GD second-level TDPES curves.  The lower panels overlay the
requested number of shifted BO surfaces at the instantaneous joint-density
peak q coordinate.  Every frame audits `total=GI+GD`; only spatially constant
scalar offsets are removed for display.
It also creates
`heavy_coordinate_dynamics.mp4` and `proton_coordinate_dynamics.mp4`:
each uses the existing exact-potential colors and definitions, while the
three field panels follow the instantaneous occupied coordinate interval.
Derived momentum, probability-transport and gauge-invariant-drive panels
carry their defining one-line equations in the title; primitive
`epsilon`, connection and overlap-link panels retain their shorter labels.
The marginal panel remains on the requested fixed display window.  The
proton panels label the density-conditioned R reduction of the first TDPES
and momentum, and the R-integrated proton current.  The latter fields include
mechanical momenta, currents, and gauge-invariant drives.  Since `a`, `b`, and
`alpha` are forward-bond link phases, the drive uses the matching native
expression `-D_forward epsilon + d_t A`.  This keeps gauge cancellation exact
on the finite grid away from the closing seam; the saved-frame time derivative
remains a temporal-resolution diagnostic and does not feed back into TDSE
propagation.

TDSE-derived one-dimensional connection profiles are lifted only inside
connected occupied support and their integer `2*pi/h` branch is matched to
the preceding saved frame.  Empty tails therefore cannot shift the occupied
packet by one winding.  The q and R coordinate-focus current panels use a
branch-free continuity reconstruction from the saved marginal densities,
with negligible boundary flux as the integration constant.  This current is
a saved-frame diagnostic; an exact five-point bond-current audit additionally
requires both the `+1` and `+2` native links.

All continuum-MCEF, discrete-MCEF and TDSE 2D momentum/current/drive maps use
a trajectory-wide robust color range computed only on occupied support.
Outliers outside the plotting range saturate the end color and are marked by
extended colorbars; the stored field values are not clipped or rescaled.

The standard TDSE renderer also produces collision-coordinate diagnostics:
`09_tdse_collision_snapshots.png`,
`10_tdse_relative_collision_diagnostics.png`,
`tdse_collision_dynamics.mp4`, and the small reusable
`tdse_collision_observables.npz`.  These show the exact stored joint density
with the `q=R` contact line, the histogrammed relative density for `s=q-R`,
the side population `P(q>R)`, and its unsmoothed saved-frame derivative.  The
latter is the continuity-law crossing rate, not an independently evaluated
microscopic link current.  Render only these outputs without re-running the
other report panels via

```bash
python -m multi_component_exact_factorization.render_tdse_collision RUN \
  --format mp4 --fps 12 --max-frames 240 --dpi 180 --animation-dpi 110
```

A Wigner or Husimi map is intentionally not inferred from `joint_density`:
it requires the off-diagonal relative-coordinate density matrix and therefore
cannot be reconstructed from a probability density alone.

## Saved diagnostics

Every saved frame contains:

- the actual `i*dY-H_h*Y` recombination residual;
- the analytically predicted flat-top mask residual and the unexplained
  remainder;
- the RK4 local product defect comparing the actual `Y(n+1)-Y(n)` with the
  four-stage recombined RHS quadrature;
- the PNC retraction's full-product change, raw PNC error and correction load;
- suppressed probability, transition fractions and maximum regularized
  `F'/F`, `chi'/chi` ratios;
- native link phases, link magnitudes, weighted link defects, discrete
  scalars, BO populations and all three marginals.
- separate left/right probabilities beyond the physical fixed centers and
  probabilities in the outer five numerical-grid cells.  The former detects
  passage beyond the ions; the latter detects approach to the periodic seam.

The archive keeps `a`, `b`, and `alpha` as principal-branch `arg(S)/h`
diagnostics.  Native discrete figures unwrap those phases along their bond
coordinate before applying the occupied-support display mask.  This is
plotting-only; propagation always uses the full complex overlap links.
Together with `sphi_q1_magnitude`, `sphi_R1_magnitude`, and
`sgamma_R1_magnitude`, these fields are a lossless polar representation of
the three native nearest-neighbour links: for example
`Sphi_q1 = magnitude*exp(1j*a*dq)`.  The archive metadata records this storage
convention explicitly, so a redundant multi-GiB complex copy is unnecessary.

The factor equations use no weighted product projection.  Therefore a small
`relative_unexplained_residual` directly tests the discretize-first spatial
algebra rather than whether a later projection hid its defect.

After a run, print a max/final audit (including q/R edge probability) with:

```bash
python -m multi_component_exact_factorization_discrete_gpu.diagnose \
  results/$(date +%Y%m%d)/discrete_mcef_bh10_01fs
```

The same boundary audit works for TDSE, discrete-MCEF, and continuum-MCEF
archives and reports first threshold-crossing times:

```bash
python -m multi_component_exact_factorization_discrete_gpu.diagnose_boundaries \
  results/$(date +%Y%m%d)/expanded_tdse_bh10_50fs \
  results/$(date +%Y%m%d)/expanded_discrete_mcef_bh10_50fs \
  results/$(date +%Y%m%d)/expanded_continuum_mcef_bh10_50fs
```

All three Born--Huang propagation drivers handle a single `Ctrl+C`
gracefully.  They finish or discard the in-flight RK4 step, append the last
fully completed finite step when it was not already saved, write a partial
NPZ archive, and mark `propagation_status.log` as `interrupted`.  Wait for the
`부분 저장 완료` message after pressing `Ctrl+C`; pressing it again can abort
the archive write itself.

Audit conditional-factor norms separately in the PNC-off tail, transition,
and occupied support without loading the large trajectory into RAM:

```bash
python -m multi_component_exact_factorization_discrete_gpu.diagnose_factor_norms \
  results/$(date +%Y%m%d)/expanded_discrete_mcef_bh10_50fs \
  --tempdir results/factor_norm_tmp
```

The same command accepts a continuum Born--Huang MCEF run.  Existing archives
provide post-retraction factor norms; runs produced with the newer verbose
diagnostics additionally report exact pre-retraction min/max values and the
number/fraction below `1e-4,1e-2,1e-1` or above `10,100,1e4`.

## Figures and movies

```bash
python -m multi_component_exact_factorization.render_all \
  results/$(date +%Y%m%d)/discrete_mcef_bh10_01fs \
  --fast
```

The existing Born--Huang report still produces its standard density,
electron/proton/heavy marginal, momentum/current/force, exact-potential and BO
surface products.  In addition to its original three movies it creates a
fixed-scale three-particle marginal movie and heavy/proton coordinate movies;
the latter reuse the exact-potential fields and move only their x display
window with occupied support.  A discrete archive adds:

```text
06_discrete_mcef_consistency.png
07_discrete_link_geometry.png
discrete_mcef_native_geometry.mp4
```

These show spatial and temporal residuals, PNC/norm, `E^(1)`, `E^(2)`, the
phase and magnitude of `S^Phi,S^Gamma`, joint density and BO transfer.  Use
`--no-animation` for PNGs only, or omit `--fast` for full-resolution movies.

Run `python -m multi_component_exact_factorization_discrete_gpu.propagate
--help` for all model and grid options.
