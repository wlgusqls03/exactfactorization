"""Same-equation kernels for the experimental moving-nucleus Gaussian-POL.

No new closure, cutoff, force, gauge, or time integrator. Native EL/POL
workflows remain untouched. In particular, force/source calculations still
use the SAME finite-Fock POL closure; they are not replaced by infinite-
basis Gaussian expectations. Scratch geometry lives for one RHS only.
"""
import numpy as np

from ..pen_perspectives_2026.model import electronic, photon_operators
from ..pen_ctmqc_2026.core import Engine, electronic_gradient, align_bands
from ..pen_ctmqc_2026.quantum_momentum import density_quantum_momentum
from .compare import GaussianPOL
from .core import State, tangent_rate
from .models import coherent_matrices


def batched_fock(z, nf, prefix=None):
    """Same recurrence as core.fock_coefficients, batched over trajectories."""
    f = np.empty((len(z), nf, z.shape[1]), complex)
    if prefix is None:
        f[:, 0] = np.exp(-abs(z)**2/2)
        start = 1
    else:
        start = min(nf, prefix.shape[1])
        f[:, :start] = prefix[:, :start]
    for n in range(start, nf):
        f[:, n] = f[:, n-1]*z/np.sqrt(n)
    return f


def sparse_coupled_terms(x, populations, integrated_forces, masses, bandwidths,
                         threshold=1e-3, method='corrected', intercept_limit_sigma=10.):
    """Native pair algebra, skipping only *identically zero* pair weights.

    The same population threshold, signed-denominator and distant-intercept
    guards are retained. Pair accumulation order and scalar reductions are
    unchanged. No Ntraj*Ntraj or Ntraj*Nstate*Nstate array is allocated.
    """
    n, states = populations.shape
    dof = x.shape[1]
    rate = np.zeros((n, states))
    force = np.zeros((n, dof))
    q2 = np.zeros((n, dof))
    attempted = disabled = distant = 0
    raw = density_quantum_momentum(x, bandwidths) if method == 'density' else None
    if method not in ('corrected', 'density'):
        raise ValueError('Unknown quantum momentum prescription')
    occupied = populations > threshold
    # These geometry reductions depend on the current ensemble, not a pair.
    origins = np.array([x[:, d].mean() for d in range(dof)])
    # Keep each reduction's memory layout as well as its mathematical order:
    # dot(strided_column,w) can round differently from dot(x[:,d]-origin,w).
    centered = [x[:, d]-origins[d] for d in range(dof)]
    lower = x.min(axis=0)-intercept_limit_sigma*bandwidths
    upper = x.max(axis=0)+intercept_limit_sigma*bandwidths
    possible = np.flatnonzero(occupied.any(axis=0))
    for il, l in enumerate(possible):
        for k in possible[:il]:
            active = occupied[:, l] & occupied[:, k]
            if not active.any():
                continue
            df = integrated_forces[:, l]-integrated_forces[:, k]
            weight = populations[:, l]*populations[:, k]*active
            q = np.zeros((n, dof))
            for d in range(dof):
                w = weight*df[:, d]
                size = np.sum(abs(w))
                if size < 1e-30:
                    continue
                attempted += 1
                if raw is not None:
                    q[:, d] = raw[:, d]
                    continue
                denominator = w.sum()
                if abs(denominator) <= 1e-10*size:
                    disabled += 1
                    continue
                center = origins[d]+np.dot(centered[d], w)/denominator
                if center < lower[d] or center > upper[d]:
                    disabled += 1
                    distant += 1
                    continue
                q[:, d] = (x[:, d]-center)/(2*bandwidths[d]**2)
            q *= active[:, None]
            coupling = np.sum(q*df/masses, axis=1)
            rate[:, l] += populations[:, k]*coupling
            rate[:, k] -= populations[:, l]*coupling
            force += 2*weight[:, None]*coupling[:, None]*df
            q2 += weight[:, None]*q*q
    info = dict(q_pair_weighted_rms=np.sqrt(np.mean(q2, axis=0)),
                q_pair_weighted_local_rms=np.sqrt(q2),
                q_disabled_directions=disabled, q_distant_directions=distant,
                q_attempted_directions=attempted,
                ct_population_rate=2*np.mean(populations*rate, axis=0),
                coefficient_norm_rate_max=float(np.max(abs(2*np.sum(populations*rate, axis=1)))))
    return rate, force, info


class CachedPOLEngine(Engine):
    """Same native POL evaluate equations, with immutable operator reuse."""
    def __init__(self, config, settings):
        if settings.perspective != 'pol':
            raise ValueError('Cached POL kernel only supports polaritonic perspective')
        super().__init__(config, settings)
        self.eye_f = np.eye(config.nf)
        ops = photon_operators(config)
        self.q = ops['q']
        self.photon_energy = np.kron(np.eye(2), ops['energy'])
        self.photon_force = config.omega*config.g*config.z*np.kron(np.eye(2), self.q)

    def hamiltonian(self, X, gradient=True):
        c, R = self.c, X[:, 0]
        h, dip = electronic(c, R)  # ALWAYS at current R, never frozen/cached.
        dse = .5*c.g**2*(dip@dip) if c.dse else np.zeros_like(dip)
        kron = lambda a, b: np.einsum('nij,ab->niajb', a, b).reshape(len(R), 2*c.nf, 2*c.nf)
        v = kron(h+dse, self.eye_f)+self.photon_energy[None]
        v += c.omega*c.g*kron(dip, self.q)
        if not gradient:
            return v
        grad = electronic_gradient(c, R)
        if c.dse:
            grad += c.g**2*c.z*dip
        vr = kron(grad, self.eye_f)+self.photon_force[None]
        return v, vr[:, None]

    def evaluate(self, state, anchor=None):
        X, P, coeff, f = (state[k] for k in ('X', 'P', 'coeff', 'integrated_forces'))
        v, grad = self.hamiltonian(X)
        energy, vectors = np.linalg.eigh(v)
        energy, vectors = align_bands(energy, vectors, anchor)
        ad = np.einsum('nik,ni->nk', vectors, coeff)
        norms = np.sum(abs(ad)**2, axis=1)
        pop = abs(ad)**2/norms[:, None]
        # Preserve the native reduction order. A matmul/diagonal contraction
        # gives identical algebra but ~1e-16 different force histories. In the
        # sensitive adaptive Gaussian flow that changed 10-fs complex states
        # by 6e-3. Do NOT trade reproducibility for that small extra speedup.
        surfaces_force = -np.einsum('nik,ndij,njk->nkd', vectors, grad, vectors)
        mean = np.einsum('nk,nkd->nd', pop, surfaces_force)
        mf = -np.einsum('ni,ndij,nj->nd', coeff.conj(), grad, coeff).real/norms[:, None]
        df = surfaces_force-mean[:, None]
        active = (pop > self.s.population_threshold) & (pop < 1-self.s.population_threshold)
        df *= active[:, :, None]
        if self.s.algorithm == 'ctmqc':
            rate, ct, info = sparse_coupled_terms(X, pop, f, self.masses, self.bandwidths,
                self.s.population_threshold, self.s.quantum_momentum, self.s.intercept_limit_sigma)
        else:
            rate, ct = np.zeros_like(pop), np.zeros_like(X)
            info = dict(q_pair_weighted_rms=np.zeros(1), q_pair_weighted_local_rms=np.zeros_like(X),
                q_disabled_directions=0, q_distant_directions=0, q_attempted_directions=0,
                ct_population_rate=np.zeros(pop.shape[1]), coefficient_norm_rate_max=0.)
        dc = -1j*np.einsum('nij,nj->ni', v, coeff)+np.einsum('nik,nk->ni', vectors, rate*ad)
        deriv = dict(X=P/self.masses, P=mf+ct, coeff=dc, integrated_forces=df)
        detail = dict(energies=energy, vectors=vectors, population=pop,
            mean_energy=np.sum(pop*energy, axis=1), mf_force=mf, ct_force=ct,
            rates=rate, active=active, **info)
        return deriv, detail


class OptimizedGaussianPOL(GaussianPOL):
    """Moving R/P + complex Gaussian state, same equations as GaussianPOL."""
    def __init__(self, config, settings, K, regularization=1e-4, tail_tolerance=1e-7,
                 *, tangent_solver='schur', tikhonov=1e-4):
        super().__init__(config, settings, K, regularization, tail_tolerance,
                         tangent_solver=tangent_solver, tikhonov=tikhonov)
        self.engine = CachedPOLEngine(config, settings)
        # Preserve the existing Gaussian model(R) construction/preset exactly;
        # cache its PARAMETERS, not its R-dependent h or dipole matrices.
        template = self.model(config.r2)
        self.internal_config, self.sigma = template.c, template.sigma

    def _projection(self, y):
        rows = y.reshape(self.n, self.width)
        z = rows[:, 2:2+self.K]
        d = rows[:, 2+self.K:2+3*self.K].reshape(self.n, 2, self.K)
        F = batched_fock(z, self.c.nf)
        S = np.exp(-abs(z[:, :, None])**2/2-abs(z[:, None, :])**2/2
                   +z[:, :, None].conj()*z[:, None, :])
        coeff = (d@F.transpose(0, 2, 1)).reshape(self.n, 2*self.c.nf)
        norm = np.einsum('nki,nij,nkj->n', d.conj(), S, d).real
        tail = abs(norm-np.sum(abs(coeff)**2, axis=1))
        self.max_tail = max(self.max_tail, float(tail.max()))
        if np.any(tail > self.tail_tolerance):
            raise ValueError('Gaussian lies outside CT Fock subspace: increase --nf; tail='+str(tail.max()))
        native = dict(X=rows[:, 0:1].real, P=rows[:, 1:2].real, coeff=coeff,
                      integrated_forces=rows[:, 2+3*self.K:].real[:, :, None])
        return native, z, d, S, F

    def native_state(self, y):
        return self._projection(y)[0]

    def rhs(self, t, y):
        self.calls += 1
        if self.calls > 300000:
            raise RuntimeError('Gaussian ensemble RHS budget exceeded')
        native, z, d, S, F = self._projection(y)
        deriv, info = self.engine.evaluate(native, self.anchor)
        out = np.zeros_like(y.reshape(self.n, self.width))
        out[:, 0] = deriv['X'][:, 0]
        out[:, 1] = deriv['P'][:, 0]
        out[:, 2+3*self.K:] = deriv['integrated_forces'][:, :, 0]
        ad = np.einsum('nik,ni->nk', info['vectors'], native['coeff'])
        Fct = np.einsum('nik,nk->ni', info['vectors'], info['rates']*ad).reshape(self.n, 2, self.c.nf)
        c = self.internal_config
        h, dip = electronic(c, native['X'][:, 0])
        if c.dse:
            h += .5*c.g**2*(dip@dip)
        h += np.eye(2)*c.omega/2  # Common unshifted material phase, as before.
        L = c.omega*c.g*self.sigma*dip
        nmetric = np.ceil(np.max(abs(z), axis=1)**2
            +14*np.sqrt(np.max(abs(z), axis=1)**2+1)+40).astype(int)
        # Bound scratch Fock metric memory. Neither these analytic recurrence
        # coefficients nor a photon q grid are propagated variables.
        block = max(1, min(128, (8*1024**2)//(32*self.K*max(self.c.nf, int(nmetric.max())))))
        for start in range(0, self.n, block):
            stop = min(self.n, start+block)
            length = max(self.c.nf, int(nmetric[start:stop].max()))
            Fb = batched_fock(z[start:stop], length, prefix=F[start:stop])
            Tb = np.zeros_like(Fb)
            Tb[:, 1:] = np.sqrt(np.arange(1, length))[None, :, None]*Fb[:, :-1]
            bc = Fct[start:stop]@F[start:stop].conj()
            bs = np.sum(d[start:stop].conj()*(Fct[start:stop]@Tb[:, :self.c.nf].conj()), axis=1)
            for j, i in enumerate(range(start, stop)):
                state = State(z[i], d[i])
                geometry = S[i], Fb[j, :nmetric[i]], Tb[j, :nmetric[i]]
                rate, audit = tangent_rate(state, *coherent_matrices(z[i], h[i], L[i], c.omega, S[i]),
                    extra_rate=(bc[j], bs[j]), shape_regularization=self.reg, geometry=geometry,
                    tangent_solver=self.tangent_solver, tikhonov=self.tikhonov)
                out[i, 2:2+3*self.K] = rate.packed()
                self.max_norm_rate = max(self.max_norm_rate, abs(audit['norm_rate']))
                self.max_constraint_residual = max(self.max_constraint_residual,
                                                   audit.get('constraint_residual_max',0.))
        return out.ravel()

    def accept(self, integrator):
        """Unchanged accepted-step alignment/threshold/reset policy."""
        state = self.native_state(integrator.y)
        E, U = np.linalg.eigh(self.engine.hamiltonian(state['X'], gradient=False))
        _, self.anchor = align_bands(E, U, self.anchor)
        pop = abs(np.einsum('nik,ni->nk', self.anchor, state['coeff']))**2
        pop /= pop.sum(axis=1)[:, None]
        active = (pop > self.s.population_threshold) & (pop < 1-self.s.population_threshold)
        rows = integrator.y.reshape(self.n, self.width)
        hist = rows[:, 2+3*self.K:]
        changed = np.any(hist[~active] != 0)
        self.history_resets += int(np.count_nonzero(hist[~active]))
        hist *= active
        if changed:
            integrator.f = self.rhs(integrator.t, integrator.y)
