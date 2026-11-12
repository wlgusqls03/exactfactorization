2026-11-12 검증 기록: grid-free complex Gaussian + Tikhonov
=========================================================

범위와 결론
-----------

새 옵션은 full-complex G_k=sum_j d_kj g_j 전개에 적용한다. 예전의
positive-density mixture Lambda 및 q-grid C 배열 전파는 수정하지 않았다.
이전 density-only 방법의 실패를 해결했다고 주장하지 않는다.

Hamiltonian은 유지하지만 finite K와 Tikhonov parameter-speed penalty는
근사 동역학을 바꾼다. q 전파 격자를 없앴다고 모든 위상·상관·분기 정보를
정확하게 보존하는 것은 아니다. R이 움직이는 경우에는 기존 POL CT force/source
및 force history를 그대로 사용한다. 독립적인 EL-derived closure가 아니다.

PEN 고정핵 NA/Rabi 40 fs, 움직이는 핵 NA/Rabi 10 fs가 실제 완료되었다.
모두 COMPLETE_NOT_CERTIFIED: 이 설정의 완료를 물리적 수렴으로 오해하지 말 것.
원격 서버 계산은 수행하지 않았고, 아래 시간은 로컬 CPU 실측이다.

수식·구현 검증
--------------

실행 환경: WSL2 Linux, MCEF conda Python, NumPy 1.23.5, Matplotlib 3.6.3.
OMP_NUM_THREADS=1, OPENBLAS_NUM_THREADS=1. 일부 독립 시험/렌더가 동시에
진행되었으므로 wall time은 전용 서버의 정확한 예측값이 아니다.

* test_coherent_gaussian*.py: 36 tests OK.
* test_gaussian*.py: 165 tests OK (기존 density/trajectory 경로 회귀 검사).
* test_pen_perspectives_2026.py: 17 tests OK.
* test_pen_ctmqc_2026.py: 12 tests OK.
* 합계 230 tests OK. git diff --check 통과.

새 검사는 독립 q-quadrature real KKT 문제와 구현 RHS 비교, norm/energy
finite difference, energy-zero shift invariance, 중복/빈 Gaussian 유지,
vacuum 정상성, source norm 보존, source에 energy-freeze 거부, dense metric과
block inverse 비교, 구/신 moving adapter 일치, 작은 moving 전파/렌더,
compact checkpoint와 no-overwrite guard를 포함한다. 독립 reference의 크기를
16에서 32로 바꾸어도 전파된 z,d 배열이 동일함을 확인했다. Reference는 RHS에
공급되지 않는다. 기본 schur 호출 결과도 명시적 기존 호출과 동일하다.

실제 고정핵 결과
----------------

모든 경로의 공통 상위 디렉터리::

    results/20261112/coherent_tikhonov_v1/

조건: 2026 two-electronic-state PEN, BO representation, g=0.01, DSE off,
Tikhonov eta=1e-4, DOP853 rtol=1e-7 / atol=1e-9 / max_step=0.5 au.
40 fs 시험의 독립 reference는 Hermite 40상태, 저장 간격 1 fs이다.
에너지는 동일한 Hamiltonian 기댓값이며, 에너지 drift와 상태 오차를 구별한다.

============================ ======== =============== =============== ===============
시험                         K        최대 state L2   최대 energy Ha  전파 시간 (s)
============================ ======== =============== =============== ===============
NA, energy constraint on      4        5.21296e-4      8.48141e-12     36.47
NA, energy constraint on      8        2.14942e-4      1.07111e-11     40.04
Rabi, energy constraint on    4        8.30611e-4      2.07198e-11     37.39
NA, energy constraint off     4        2.65714e-4      2.54374e-12     32.47
============================ ======== =============== =============== ===============

NA K4/K8의 최대 density L1 오차는 각각 3.79789e-4 / 1.73707e-4,
S1 population 오차는 5.47683e-6 / 4.03079e-6,
photon-number 오차는 5.41434e-6 / 3.91481e-6이었다.
K를 두 배로 했다고 이 작은 문제의 실행시간이 두 배가 되지는 않았다.
하지만 K에 대한 단조 수렴이나 항상 같은 비용 비율을 보장하지 않는다.

에너지 제약 off도 매우 잘 보존되었고, 이 사례에서는 state 오차도 더 작았다.
복소 tangent와 Hermitian ridge inverse에서는 energy rate가 이미 0일 수 있다.
명시적 에너지 제약이 항상 필요한 안정화 항이거나 정확도 개선이라고 말할
근거가 없다. 매우 작은 RHS 차이가 ill-conditioned parameter 경로에 영향을
줄 수 있으므로, 에너지뿐 아니라 상태/관측량 및 tolerance 수렴을 확인해야 한다.

fixedR_10fs/에는 NA/Rabi 각각 K=4,8, eta=1e-3,1e-4 및 기존 Schur K4의
총 10개 시험을 보존했다. 모두 10 fs 완료 및 PNG/PDF/MP4 생성.
이 sweep은 처음 구현한 dense full-tangent square-root solver로 실행했다.
최종 코드/40 fs 시험은 같은 목적함수의 block square-root solver를 사용한다.
두 구현의 동등성은 독립 dense/quadrature 검사로 검증했지만 floating-point
trajectory까지 동일하다고 주장하지 않는다. 각 config의 source_hash 참조.

실제 움직이는 핵 결과와 비용
----------------------------

moving_na_10fs/, moving_rabi_10fs/: Ntraj=4, seed=2026, K=4, nf=16,
QD nr=128, bare S1 x vacuum, DSE off, g=0.01, on-resonance preset.
Native EL/POL/QD dt=0.05 au, Gaussian DOP853 max_step=0.5 au,
rtol=2e-6, atol=2e-8. 저장 간격 0.5 fs. R,P는 매 RHS에서 움직인다.
Moving CTMQC에서는 내부 에너지를 고정하는 제약을 적용하지 않았다.

=================== =============== =============== =============== ===============
10 fs run wall (s)   QD              EL              POL             Gaussian
=================== =============== =============== =============== ===============
NA                  4.16            11.86           335.17          49.14
Rabi                4.85            14.79           348.56          43.69
=================== =============== =============== =============== ===============

위 wall은 setup+propagation+diagnostics이며 렌더링은 제외한다. Rabi Gaussian의
구체적 분해는 setup 0.017 s, propagation 43.397 s, diagnostics 0.271 s,
save 0.007 s이다. Moving PNG/PDF/MP4 렌더링은 약 7--10 s였다.
NA는 상세 타이머 추가 전에 실행되어 run wall만 남아 있다. 과거 값에 없는
세부 시간을 역으로 만들어 기록하지 않았다.

NA Gaussian과 POL의 공통 10 fs 구간 최대 차이는 S1 population 2.7010e-5,
photon number 3.9189e-5이다. 두 방법의 energy drift는 약 1.8e-3 Ha로,
작은 Gaussian projection 오차가 native CTMQC의 drift를 없애지는 않는다.

QD 대비 S1 population MAE:

* NA: EL 0.09485, POL 0.12399, Gaussian 0.12400.
* Rabi: EL 0.30936, POL 1.8882e-5, Gaussian 2.6229e-5.

QD 대비 photon-number MAE:

* NA: EL 0.50858, POL 0.12385, Gaussian 0.12386.
* Rabi: EL 0.72317, POL 2.1969e-4, Gaussian 2.2741e-4.

이 값은 수렴된 method ranking이 아니다. Ntraj=4에서 EL vacuum Wigner
photon-number estimator는 초기부터 약 -0.4가 되며 표본 편향이 크다.
Gaussian/POL이 같은 작은 핵 표본을 쓴다는 것도 QD 수렴을 보장하지 않는다.
NA에서는 Gaussian이 EL보다 population 정확도가 좋지도 않았다.

단일 RHS 비용과 중요한 반례
---------------------------

cost/initial_rhs.json은 Ntraj=4, nf=16, 초기 상태의 20회 median이다.
EL 0.215 ms, POL 9.987 ms; Tikhonov Gaussian K=1/2/4/8의 전체 receipt를
저장했다. K4는 3.854 ms, K8은 4.384 ms였다. 모든 RHS가 POL force/source
비용을 포함한다. 전체 run 속도는 RHS 횟수와 적분기에도 의존한다.

cost/initial_rhs_nf2.json에서는 nf=2인 더 작은 POL과 비교했다.
EL 0.206 ms, POL 0.442 ms, Gaussian K4 3.190 ms이다.
즉 이 조건에서는 Gaussian이 POL보다 약 7.2배 느린 RHS다.
위 nf=16의 유리한 시간만으로 "항상 EL과 POL 사이"라고 결론내릴 수 없다.
nf=2 값은 초기 RHS만 측정했으며 nf=2로 10 fs Gaussian 전파가 수렴했다는
의미가 아니다. Gaussian CT Fock tail guard는 그대로 남아 있다.

비교 baseline은 저장소 Python CTMQC다. 저자 Fortran G-CTMQC의 속도 비교가
아니며, 물리 근사/상태공간/implementation/적분기의 효과가 섞여 있다.

그림·동영상·용량
----------------

* fixedR_40fs_na_K4/plots/conditional_dynamics.mp4
* fixedR_40fs_na_K8/plots/conditional_dynamics.mp4
* fixedR_40fs_rabi_K4/plots/conditional_dynamics.mp4
* fixedR_40fs_na_K4_energy_off/plots/conditional_dynamics.mp4
* moving_na_10fs/plots/moving_gaussian/moving_dynamics.mp4
* moving_rabi_10fs/plots/moving_gaussian/moving_dynamics.mp4
* fixedR_40fs_K_comparison.png 및 .pdf
* fixedR_10fs/regularization_summary_nonadiabatic.png 및 _rabi.png
* cost/initial_rhs.png 및 initial_rhs_nf2.png

각 movie 옆에 번호 붙은 PNG와 summary PDF가 있다. 실제 PNG를 열어 패널,
범례, 축/스케일을 확인했고 ffprobe로 MP4 프레임수·고정해상도를 확인했다.
Fixed 40 fs movie는 1800x1000 / 41 frames / 5.125 s playback,
moving 10 fs movie는 1900x1100 / 21 frames / 2.625 s playback이다.
물리시간과 재생시간은 다르다. --every-fs를 작게 하면 프레임이 늘어난다.

NA K4 40 fs는 데이터 약 0.118 MiB, 그림/동영상 포함 약 2.35 MiB였다.
Moving NA 10 fs 네 방법 비교는 데이터 약 0.223 MiB, media 포함 약 2.28 MiB.
이는 작은 pilot의 실제 크기이며 large-Ntraj/full-grid 결과 용량이 아니다.
고정핵 Gaussian 전파변수는 K4에서 12 complex, K8에서 24 complex.
Moving K4/nf16에서는 핵 및 POL force history를 포함하여 trajectory당
46 complex slots를 저장한다. q-grid wavefunction movie frames는 저장하지 않는다.

미검증·제한
-----------

* 이번 옵션으로 움직이는 핵 CTMQC 40 fs / large Ntraj / server production은
  수행하지 않았다. 10 fs pilot의 성공으로 장시간 안정성을 보증하지 않는다.
* CBO/BO basis truncation, nf, 핵 표본, 시간간격 수렴은 별도 과제다.
* MCEF-local nx17/K4의 0.1 fs smoke도 완료했으나 초기 state fitting 오차가
  8.90e-3이었다. 이는 기존 polynomial local surrogate의 호환성 시험일 뿐,
  원래 full MCEF의 장시간 검증이나 정확도 개선 결과가 아니다.
* Exact outer a,b,alpha,epsilon 전체를 classical ensemble에서 고유하게
  복원하지 않는다. 새 동영상은 저장된 conditional G에 대한 진단만 보여준다.
* Hamiltonian의 heavy/nuclear 힘, CT source, hopping 규칙은 새로 만들지 않았다.
  기존 코드/기본값/결과를 보존했고, focused commit에는 새 옵션과 진단만 넣는다.

실행 명령은 TIKHONOV_GUIDE.rst에 정리되어 있다. 먼저 제공된 회귀검사와
작은 pilot을 재현하고, 매번 새 output 디렉터리를 사용할 것.

구현 위치 (이 변경 시점의 줄 번호)
----------------------------------

아래 .py/.rst 경로의 기준 디렉터리는
multi_component_exact_factorization/coherent_gaussian/ 이다.

* regularized.py 28--222: coherent metric, block square-root inverse,
  real constraint Schur solve, full_tikhonov_rate.
* core.py 71--93: 새 solver의 opt-in dispatch. 아래 기존 Schur 수식은 유지.
* fast.py 161--239: optimized moving adapter에 solver/source audit 연결.
* compare.py 28--136, 146--288: legacy adapter 연결, 실제 핵 전파 driver,
  stage timing, --movies CLI, 자동 후처리.
* experiment.py 96--156, 177--344: fixed-R metric/driver/CLI에 옵션·기록 추가.
* cost.py 9--26: timed_section, render_receipt (전파 결과와 렌더 시간을 분리).
* moving_render.py 23--188: prepare_moving, render_moving; compact state에서
  q-display reconstruction, 안정된 축의 PNG/PDF/MP4 및 media_manifest.
* render.py 47--129, 174--222: fixed movie 비용 기록, K비교 control 검사,
  moving renderer CLI 연결. 25행의 EL label에 Wigner를 명시.
* benchmark.py 26--58, 90--150: K/solver/RHS 비용 비교, render_benchmark, CLI.
* regularization_audit.py 16--124: K/eta sweep, 실제 실패 기록, 모델별 요약그림,
  --render-only. Legacy에 없는 constraint residual을 0으로 만들지 않음.
* README.rst 및 TIKHONOV_GUIDE.rst: 호환성/수식/한계/재현 명령.
* TIKHONOV_VALIDATION_20261112.rst: 이 실측 검증 기록.
* tests/test_coherent_gaussian_regularized.py 1--222 (저장소 루트 기준):
  독립 수식 검사, 구 경로 일치, reference 비의존성, 전파·저장·렌더 검사.

생성된 results는 git에 넣지 않는다. 기존 untracked paper/VSC 파일이나
다른 사용자의 수정도 이 commit에 포함하지 않는다.
