"""Grid-free, full-tangent Tikhonov projection with explicit rate constraints.

This is an opt-in alternative to the legacy shape-only Schur filter, not a
change to native CTMQC or to the old positive-density Gaussian method.

In the instantaneous mean-energy rotating frame, minimize
    ||B v - [-i(H-E) psi + source]||^2 + eta^2 ||v||^2.
The physical derivative is B v - i E psi.  The complex expectation of the
source fixes norm/phase rates; optionally the normalized energy rate is zero
for a stationary, source-free H.  No state is renormalized after a step.

B contains coefficient and shape tangents.  Its square root is evaluated by
analytic coherent-state Fock recurrence, NOT by propagating a q/Fock grid.
This recurrence is metric scratch space only; Hamiltonian matrix elements
are supplied by the existing model, including its basis-derivative terms.

Regularized parametric least squares and conservation constraints:
Feischl, Lasser, Lubich & Nick, arXiv:2403.19234, sections 2 and 7.
The mean-energy centering and the mapping to normalized coherent parameters
are explicitly part of this implementation's contract.
"""
import numpy as np
from scipy.linalg import svd

from .core import State, overlap, fock_coefficients


def _geometry(state, geometry=None):
    z, d = state.z, state.d
    K = len(z)
    length = int(np.ceil(max(abs(z))**2 + 14*np.sqrt(max(abs(z))**2+1) + 40))
    if geometry is None:
        S = overlap(z)
        F = fock_coefficients(z, length)
        T = np.zeros_like(F)
        T[1:] = np.sqrt(np.arange(1, length))[:, None]*F[:-1]
    else:
        S, F, T = geometry
        if S.shape != (K, K) or F.shape != (length, K) or T.shape != F.shape:
            raise ValueError('Coherent geometry must match the current tangent metric')
    tail = float(np.max(abs(np.diag(S)-np.sum(abs(F)**2, axis=0))))
    if tail > 1e-11 or not np.all(np.isfinite(F)) or not np.all(np.isfinite(T)):
        raise ValueError('Coherent metric recurrence is unresolved; no grid fallback')
    return S, F, T, tail


def _block_metric(F, T, d, eta, rtol):
    """Full-tangent ridge inverse using K-column square roots, not an Ne*K SVD.

    Eliminating coefficients gives the PSD residual factor
      d*(T-F L), eta*d*L, eta*I,   L=(F^dagger F+eta^2 I)^-1 F^dagger T.
    This is algebraically the SAME full Tikhonov objective, not the legacy
    shape-only filter. Work arrays scale with Ne*nmetric*K, not Ne^2*K.
    """
    ne, K = d.shape
    Uf, sf, Vhf = svd(F, full_matrices=False, check_finite=False)
    Vf = Vhf.conj().T

    def coefficient_inverse(rhs):
        projected = Vhf@rhs
        divisor = sf**2+eta**2
        out = Vf@(projected/divisor if rhs.ndim == 1 else projected/divisor[:, None])
        if F.shape[0] < K:
            out += (rhs-Vf@projected)/eta**2
        return out

    cross = F.conj().T@T
    Lt = coefficient_inverse(cross)
    perpendicular = T-F@Lt
    factor = np.concatenate(((d[:, None, :]*perpendicular[None]).reshape(-1, K),
                             (eta*d[:, None, :]*Lt[None]).reshape(-1, K),
                             eta*np.eye(K)), axis=0)
    _, shape_s, shape_vh = svd(factor, full_matrices=False, check_finite=False)
    cs = d[:, None, :]*cross[None]
    L = d[:, None, :]*Lt[None]

    def inverse(rhs):
        one = rhs.ndim == 1
        values = rhs[:, None] if one else rhs
        rc = values[:ne*K].reshape(ne, K, -1)
        u0 = coefficient_inverse(rc.transpose(1, 0, 2).reshape(K, -1))
        u0 = u0.reshape(K, ne, -1).transpose(1, 0, 2)
        rz = values[ne*K:]-np.einsum('kij,kim->jm', cs.conj(), u0)
        vz = shape_vh.conj().T@((shape_vh@rz)/shape_s[:, None]**2)
        vc = u0-np.einsum('kij,jm->kim', L, vz)
        out = np.concatenate((vc.reshape(ne*K, -1), vz), axis=0)
        return out[:, 0] if one else out

    def action(v):
        return v[:ne*K].reshape(ne, K)@F.T+(d*v[ne*K:][None])@T.T

    def adjoint(value):
        return np.r_[(value@F.conj()).ravel(),
                     np.sum(d.conj()*(value@T.conj()), axis=0)]

    keep = sf > max(1e-14, np.sqrt(rtol)*sf[0])
    # Rank is diagnostic only. No dropped direction enters the inverse above.
    rest = T-Uf[:, keep]@(Uf[:, keep].conj().T@T)
    small_s = svd((d[:, None, :]*rest[None]).reshape(-1, K),
                  compute_uv=False, check_finite=False)
    rank_shape = int(np.count_nonzero(small_s > max(1e-14, np.sqrt(rtol)*max(sf[0], small_s[0]))))
    frob2 = ne*np.linalg.norm(F)**2+np.sum(abs(d)**2*np.sum(abs(T)**2, axis=0)[None])
    return inverse, action, adjoint, sf, keep, rank_shape, float(frob2), shape_s


def _constrain(v, inverse, covectors, targets, tolerance):
    """Real equality constraints 2 Re(c_j^dagger v)=target_j.

    Solve the small real Schur problem in scaled constraint coordinates.
    Redundant constraints are allowed only if the physical residual passes.
    No parameter/weight is removed, floored, or clipped.
    """
    covectors = np.column_stack(covectors)
    targets = np.asarray(targets, dtype=float)
    scales = np.maximum(np.linalg.norm(covectors, axis=0), 1e-14)
    C = covectors/scales
    W = inverse(C)
    small = 2*np.real(C.conj().T@W)
    small = (small+small.T)/2
    mismatch = targets/scales-2*np.real(C.conj().T@v)
    multiplier, _, rank, _ = np.linalg.lstsq(small, mismatch, rcond=1e-12)
    correction = W@multiplier
    result = v+correction
    residual = 2*np.real(covectors.conj().T@result)-targets
    if not np.all(np.isfinite(result)) or np.max(abs(residual)) > tolerance:
        raise FloatingPointError('Regularized rate constraints are unresolved: '+str(residual))
    stationarity = np.linalg.norm(small@multiplier-mismatch)
    return result, correction, dict(constraint_rank=int(rank),
        constraint_count=len(targets), constraint_residual_max=float(np.max(abs(residual))),
        constraint_scaled_residual=float(stationarity))


def full_tikhonov_rate(state, H00, H10, *, eta=1e-4, rtol=1e-10,
                      conserve=False, extra_rate=None, geometry=None,
                      constraint_tolerance=1e-10):
    """All-tangent regularization; no hard singular-value cutoff in the solve.

    eta is an ABSOLUTE tangent singular-value scale in dimensionless coherent
    coordinates. rtol is used for rank diagnostics only. Energy constraints
    are refused for CTMQC/driven sources, where internal energy need not be
    conserved. The source norm/phase rates are preserved instead of silently
    suppressing them. An explicit R-dependent work term is not frozen here.
    """
    if not np.isfinite(eta) or eta <= 0:
        raise ValueError('Full-tangent Tikhonov eta must be finite and positive')
    if not np.isfinite(rtol) or not 0 < rtol < 1:
        raise ValueError('Rank diagnostic tolerance must lie between zero and one')
    if conserve and extra_rate is not None:
        raise ValueError('Do not freeze internal energy for a CTMQC/driven RHS')
    z, d = np.asarray(state.z), np.asarray(state.d)
    if (z.ndim != 1 or not len(z) or d.ndim != 2 or d.shape[1] != len(z)
            or not np.all(np.isfinite(state.packed()))):
        raise ValueError('Finite coherent z[K] and d[Ne,K] required')
    K, ne = len(z), len(d)
    expected = (K, ne, K, ne)
    if H00.shape != expected or H10.shape != expected:
        raise ValueError('Hamiltonian blocks must have [K,Ne,K,Ne] shape')
    if (not np.all(np.isfinite(H00)) or not np.all(np.isfinite(H10))
            or not np.allclose(H00, H00.transpose(2, 3, 0, 1).conj(),
                               rtol=1e-11, atol=1e-12)):
        raise ValueError('Finite Hermitian Hamiltonian blocks required')
    S, F, T, tail = _geometry(state, geometry)
    bc = np.einsum('ikjl,lj->ki', H00, d)
    bs = np.einsum('ki,ikjl,lj->i', d.conj(), H10, d)
    b = np.r_[bc.ravel(), bs]  # B^dagger H psi, from physical model blocks.
    nc = d@S.T
    cs = d[:, None, :]*z.conj()[None, :, None]*S[None]
    ns = np.einsum('kij,ki->j', cs.conj(), d)
    n = np.r_[nc.ravel(), ns]  # B^dagger psi, analytic infinite-space overlap.
    norm = float(np.vdot(d, nc).real)
    if not np.isfinite(norm) or norm <= 0:
        raise ValueError('Positive finite coherent-state norm required')
    E = float(np.vdot(d, bc).real/norm)
    source = np.zeros_like(b)
    source_expectation = 0j
    if extra_rate is not None:
        ec, es = (np.asarray(x) for x in extra_rate)
        if ec.shape != d.shape or es.shape != z.shape or not np.all(np.isfinite(np.r_[ec.ravel(), es])):
            raise ValueError('Source projections must match coefficient and shape tangents')
        source = np.r_[ec.ravel(), es]
        source_expectation = np.vdot(d, ec)
    beta = -1j*(b-E*n)+source
    inverse, action, adjoint, sf, keep, shape_rank, frob2, shape_s = _block_metric(F, T, d, eta, rtol)
    v0 = inverse(beta)
    energy_covector = (b-E*n)/norm
    covectors = [n, 1j*n]
    targets = [2*source_expectation.real, 2*source_expectation.imag]
    if conserve:
        covectors.append(energy_covector)
        targets.append(0.)
    v, correction, ca = _constrain(v0, inverse, covectors, targets, constraint_tolerance)
    # Restore the exact material Schrödinger phase. This prevents an arbitrary
    # constant energy-zero shift from changing regularization of the shape.
    phase = np.r_[(-1j*E*d).ravel(), np.zeros(K, complex)]
    full, raw = v+phase, v0+phase
    zdot = full[ne*K:]
    ddot = full[:ne*K].reshape(ne, K)+d*np.real(z.conj()*zdot)[None]
    nrate = lambda x: float(2*np.real(np.vdot(n, x)))
    erate = lambda x: float(2*np.real(np.vdot(energy_covector, x)))
    rank = ne*int(keep.sum())+shape_rank
    sa = dict(rank=int(keep.sum()), size=K,
        condition=float((sf[0]/sf[keep][-1])**2) if keep.any() else None,
        square_root_fock_terms=len(F), fock_metric_tail=tail)
    za = dict(rank=min(K, shape_rank), size=K, smooth_filter_active=True,
              smooth_filter_scale=eta, rank_policy='diagnostic_only_no_truncation')
    audit = dict(norm=norm, energy=E, coefficient_metric=sa, shape_metric=za,
        raw_norm_rate=nrate(raw), raw_energy_rate=erate(raw),
        norm_rate=nrate(full), energy_rate=erate(full),
        constraint_correction_norm=float(np.linalg.norm(action(correction))),
        max_z_speed=float(np.max(abs(zdot))),
        shape_equation_defect=float(np.linalg.norm((adjoint(action(v))-beta)[ne*K:])),
        tangent_solver='tikhonov', tikhonov_eta=float(eta), full_tangent_rank=rank,
        full_tangent_size=ne*K+K, min_coefficient_singular_value=float(sf[-1]),
        min_regularized_shape_singular_value=float(shape_s[-1]),
        regularized_condition=float((frob2+eta**2)/eta**2),
        full_tangent_rank_policy='block_rank_estimate_for_diagnostics_only',
        metric_solver='block_square_root_same_full_tikhonov_objective',
        rotating_frame_parameter_rate_norm=float(np.linalg.norm(v)),
        regularization_penalty=float(eta**2*np.vdot(v, v).real),
        source_norm_rate=float(2*source_expectation.real),
        no_propagated_q_grid=True, energy_constraint=bool(conserve), **ca)
    return State(zdot, ddot), audit
