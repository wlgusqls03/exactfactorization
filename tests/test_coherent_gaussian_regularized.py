"""Independent quadrature/KKT gates for opt-in grid-free Tikhonov dynamics."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from multi_component_exact_factorization.coherent_gaussian.core import (
    State, gaussian, overlap, tangent_rate, evaluate, fock_coefficients)
from multi_component_exact_factorization.coherent_gaussian.models import Pen
from multi_component_exact_factorization.coherent_gaussian.experiment import (
    quadrature, initial_state, run)


class RegularizedCoherentTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(319)
        z = np.array([-.6+.2j, .5-.4j, 1.+.6j])
        d = rng.normal(size=(2, 3))+1j*rng.normal(size=(2, 3))
        d /= np.sqrt(np.einsum('ki,ij,kj', d.conj(), overlap(z), d).real)
        self.state = State(z, d)
        self.model = Pen(g=.03, representation='diabatic', dse=True)

    def rhs(self, state=None, **kwargs):
        state = self.state if state is None else state
        return tangent_rate(state, *self.model.matrices(state),
                            tangent_solver='tikhonov', **kwargs)

    def test_independent_quadrature_constrained_kkt(self):
        """Neither analytic metric assembly nor the production constraint solver is reused."""
        s, m, eta = self.state, self.model, .003
        q, w = quadrature(m.sigma, 0., 128)
        g, _, gqq = gaussian(q, s.z, m.sigma)
        T = (q[:, None]/m.sigma-s.z)*g
        B = np.concatenate((np.kron(np.eye(2), g),
                            (s.d[:, None, :]*T[None]).reshape(-1, len(s.z))), axis=1)
        weights = np.tile(w, 2)
        G = g@s.d.T
        HG = -(gqq@s.d.T)/(2*m.mass)+np.einsum('qkl,ql->qk', m.potential(q), G)-m.energy_shift*G
        psi, hp = G.T.ravel(), HG.T.ravel()
        norm = np.vdot(psi, weights*psi).real
        E = np.vdot(psi, weights*hp).real/norm
        metric = B.conj().T@(weights[:, None]*B)+eta**2*np.eye(B.shape[1])
        beta = B.conj().T@(weights*(-1j*(hp-E*psi)))
        n = B.conj().T@(weights*psi)
        e = B.conj().T@(weights*(hp-E*psi))/norm
        for conserve in (False, True):
            covectors = np.column_stack([n, 1j*n]+([e] if conserve else []))
            constraint = 2*np.concatenate((covectors.real.T, covectors.imag.T), axis=1)
            real_metric = np.block([[metric.real, -metric.imag], [metric.imag, metric.real]])
            full = np.block([[real_metric, constraint.T],
                             [constraint, np.zeros((len(constraint), len(constraint)))]])
            solution = np.linalg.solve(full, np.r_[beta.real, beta.imag, np.zeros(len(constraint))])
            size = len(beta)
            expected = solution[:size]+1j*solution[size:2*size]
            expected[:s.d.size] -= 1j*E*s.d.ravel()
            rate, audit = self.rhs(tikhonov=eta, conserve=conserve)
            u = rate.d-s.d*np.real(s.z.conj()*rate.z)[None]
            assert_allclose(np.r_[u.ravel(), rate.z], expected, rtol=2e-8, atol=2e-9)
            self.assertLess(abs(audit['norm_rate']), 1e-11)
            if conserve:
                self.assertLess(abs(audit['energy_rate']), 1e-11)

    def test_norm_energy_finite_difference_without_state_repair(self):
        rate, audit = self.rhs(conserve=True, tikhonov=.01)
        s, dt = self.state, 1e-5
        def measure(sign):
            trial = State(s.z+sign*dt*rate.z, s.d+sign*dt*rate.d)
            H, _ = self.model.matrices(trial)
            norm = np.einsum('ki,ij,kj', trial.d.conj(), overlap(trial.z), trial.d).real
            energy = np.einsum('ki,ikjl,lj', trial.d.conj(), H, trial.d).real/norm
            return np.array([norm, energy])
        assert_allclose((measure(1)-measure(-1))/(2*dt), 0., atol=2e-9)
        self.assertLess(audit['constraint_residual_max'], 1e-11)

    def test_energy_zero_shift_does_not_change_shape_or_ray_dynamics(self):
        s, shift = self.state, .73
        base, _ = self.rhs(conserve=True, tikhonov=.01)
        self.model.energy_shift -= shift
        changed, _ = self.rhs(conserve=True, tikhonov=.01)
        assert_allclose(changed.z, base.z, atol=1e-10)
        assert_allclose(changed.d, base.d-1j*shift*s.d, atol=1e-10)

    def test_empty_and_duplicate_gaussians_are_retained(self):
        s = State(np.array([0j, 0j, .7+.2j, -.5j]),
                  np.array([[0, 0, 0, 0], [1., 0., 1e-14, 0.]], complex))
        rate, a = self.rhs(s, conserve=True, tikhonov=1e-3)
        self.assertEqual(rate.d.shape, (2, 4))
        self.assertEqual(rate.z.shape, (4,))
        self.assertTrue(np.all(np.isfinite(rate.packed())))
        self.assertLess(a['full_tangent_rank'], a['full_tangent_size'])
        self.assertLess(abs(a['energy_rate']), 1e-10)
        self.assertLess(abs(a['norm_rate']), 1e-10)
        assert_array_equal(s.d[:, 1], [0., 0.])

    def test_free_vacuum_including_ghosts_and_no_q_evaluation(self):
        m = Pen(g=0.)
        for K in (1, 4, 8):
            s, _ = initial_state(m, K)
            blocks = m.matrices(s)
            with patch('multi_component_exact_factorization.coherent_gaussian.core.gaussian',
                       side_effect=AssertionError('No propagation q grid allowed')):
                rate, a = tangent_rate(s, *blocks, tangent_solver='tikhonov', conserve=True)
            q, w = quadrature(m.sigma, 0., 96)
            g = gaussian(q, s.z, m.sigma)[0]
            gd = g*((q[:, None]/m.sigma-s.z)*rate.z-np.real(s.z.conj()*rate.z))
            Gdot = g@rate.d.T+gd@s.d.T
            self.assertLess(np.sqrt(np.sum(w[:, None]*abs(Gdot)**2)), 1e-9)
            self.assertTrue(a['no_propagated_q_grid'])

    def test_source_norm_is_preserved_not_frozen(self):
        s = self.state
        F = fock_coefficients(s.z, 64)
        T = np.zeros_like(F)
        T[1:] = np.sqrt(np.arange(1, 64))[:, None]*F[:-1]
        source = (.2+.3j)*(s.d@F.T)
        bc = source@F.conj()
        bs = np.sum(s.d.conj()*(source@T.conj()), axis=0)
        _, a = self.rhs(extra_rate=(bc, bs))
        self.assertAlmostEqual(a['norm_rate'], .4, places=10)
        with self.assertRaisesRegex(ValueError, 'Do not freeze'):
            self.rhs(extra_rate=(bc, bs), conserve=True)

    def test_regularization_is_explicit_and_legacy_default_unchanged(self):
        blocks = self.model.matrices(self.state)
        old, a = tangent_rate(self.state, *blocks)
        explicit, b = tangent_rate(self.state, *blocks, tangent_solver='schur')
        assert_array_equal(old.packed(), explicit.packed())
        self.assertEqual(a, b)
        for eta in (0., -1., float('nan')):
            with self.assertRaises(ValueError):
                self.rhs(tikhonov=eta)
        for eta in (1e-3, 1e-2):
            _, a = self.rhs(tikhonov=eta)
            self.assertEqual(a['tikhonov_eta'], eta)

    def test_block_inverse_matches_dense_full_tikhonov_metric(self):
        from multi_component_exact_factorization.coherent_gaussian.regularized import _geometry, _block_metric
        rng=np.random.default_rng(813)
        for ne,K in ((2,3),(7,5),(4,8)):
            z=.7*(rng.normal(size=K)+1j*rng.normal(size=K))
            z[1]=z[0]  # Also exercise coincident packets; ridge keeps directions.
            d=rng.normal(size=(ne,K))+1j*rng.normal(size=(ne,K))
            s=State(z,d)
            _,F,T,_=_geometry(s)
            eta=.03
            inverse,action,adjoint,*_=_block_metric(F,T,d,eta,1e-10)
            B=np.c_[np.kron(np.eye(ne),F),(d[:,None,:]*T[None]).reshape(-1,K)]
            metric=B.conj().T@B+eta**2*np.eye(B.shape[1])
            rhs=rng.normal(size=(B.shape[1],3))+1j*rng.normal(size=(B.shape[1],3))
            assert_allclose(inverse(rhs),np.linalg.solve(metric,rhs),rtol=2e-8,atol=2e-8)
            v=rhs[:,0]
            assert_allclose(action(v).ravel(),B@v,atol=1e-12)
            assert_allclose(adjoint(action(v)),B.conj().T@(B@v),atol=1e-11)

    def test_moving_render_and_cost_from_compact_states(self):
        from multi_component_exact_factorization.coherent_gaussian.compare import run_comparison
        from multi_component_exact_factorization.coherent_gaussian.moving_render import prepare_moving, render_moving
        with tempfile.TemporaryDirectory() as tmp:
            summary=run_comparison(tmp,end_fs=.01,every_fs=.005,ntraj=2,nf=8,nr=32,K=2,
                                   methods=('gaussian',),tangent_solver='tikhonov')
            self.assertEqual(summary['gaussian']['status'],'COMPLETE_NOT_CERTIFIED')
            self.assertGreater(summary['gaussian']['propagation_seconds'],0)
            self.assertGreater(summary['gaussian']['diagnostics_seconds'],0)
            data=prepare_moving(tmp,nq_plot=101)
            self.assertEqual(data['density'].shape,(3,101))
            self.assertGreater(np.max(abs(data['R'][-1]-data['R'][0])),0.)
            receipt=render_moving(tmp,movies=False)
            self.assertTrue(receipt['no_propagation'])
            self.assertTrue(receipt['nuclear_trajectory_moves'])
            self.assertEqual(len(receipt['snapshot_indices']),2)
            self.assertTrue((Path(tmp)/'plots/moving_gaussian/render_cost.json').exists())

    def test_moving_nucleus_adapters_agree_without_energy_freeze(self):
        from multi_component_exact_factorization.coherent_gaussian.compare import GaussianPOL
        from multi_component_exact_factorization.coherent_gaussian.fast import OptimizedGaussianPOL
        from multi_component_exact_factorization.pen_perspectives_2026.resonance import paper_config
        from multi_component_exact_factorization.pen_ctmqc_2026.core import Settings
        c = paper_config('nonadiabatic', 'on', nf=12, nr=32, g=.01)
        settings = Settings(perspective='pol', ntraj=4, initial='bare')
        old, fast = [cls(c, settings, 4, tangent_solver='tikhonov')
                     for cls in (GaussianPOL, OptimizedGaussianPOL)]
        y = old.initial()
        assert_allclose(fast.initial(), y, atol=1e-14)
        a, b = old.rhs(0., y), fast.rhs(0., y)
        assert_allclose(a, b, atol=1e-9, rtol=1e-6)
        rows = b.reshape(fast.n, fast.width)
        self.assertGreater(np.max(abs(rows[:, 0])), 0.)
        self.assertGreater(np.max(abs(rows[:, 1])), 0.)
        self.assertLess(fast.max_constraint_residual, 1e-10)

    def test_driver_persists_solver_and_compact_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = run(Pen(g=0.), 4, tmp, end_fs=.01, every_fs=.005,
                         tangent_solver='tikhonov', tikhonov=1e-3, energy_constraint=True)
            self.assertEqual(result['status'], 'COMPLETE_NOT_CERTIFIED')
            self.assertLess(result['max_state_l2'], 1e-9)
            config = json.loads((Path(tmp)/'config.json').read_text())
            self.assertEqual(config['regularization_scope'], 'full_tangent')
            self.assertTrue(config['no_propagated_q_grid'])
            with np.load(Path(tmp)/'checkpoint.npz') as archive:
                self.assertEqual(archive['y'].shape, (12,))
            with self.assertRaises(FileExistsError):
                run(Pen(), 4, tmp, tangent_solver='tikhonov')

    def test_reference_resolution_does_not_feed_propagation(self):
        with tempfile.TemporaryDirectory() as tmp:
            states=[]
            for nf in (16,32):
                out=Path(tmp)/str(nf)
                result=run(Pen(g=.01),4,out,end_fs=.03,every_fs=.01,
                           nf_reference=nf,tangent_solver='tikhonov',energy_constraint=True)
                self.assertEqual(result['status'],'COMPLETE_NOT_CERTIFIED')
                with np.load(out/'states.npz') as archive:states.append(archive['y'].copy())
            assert_array_equal(*states)


if __name__ == '__main__':
    unittest.main()
