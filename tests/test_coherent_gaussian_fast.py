"""Same-equation optimization gates; native CTMQC remains the oracle."""
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from multi_component_exact_factorization.coherent_gaussian.core import (
    State, overlap, fock_coefficients, tangent_rate)
from multi_component_exact_factorization.coherent_gaussian.models import Pen
from multi_component_exact_factorization.coherent_gaussian.compare import GaussianPOL
from multi_component_exact_factorization.coherent_gaussian.fast import (
    batched_fock, sparse_coupled_terms, CachedPOLEngine, OptimizedGaussianPOL)
from multi_component_exact_factorization.coherent_gaussian.optimization_audit import perturbed_state
from multi_component_exact_factorization.pen_ctmqc_2026.core import Engine, Settings, hamiltonian
from multi_component_exact_factorization.pen_ctmqc_2026.quantum_momentum import coupled_terms
from multi_component_exact_factorization.pen_perspectives_2026.resonance import paper_config


def same_dict(a, b, atol=1e-12, rtol=1e-11):
    assert set(a) == set(b)
    for key in a:
        assert_allclose(a[key], b[key], atol=atol, rtol=rtol, err_msg=key)


class FastCoherentTests(unittest.TestCase):
    def test_fock_batch_and_prefix_are_same_recurrence(self):
        z = np.array([[0j, .7+.4j], [-1+.1j, .05j]])
        F = batched_fock(z, 65)
        assert_array_equal(F, np.stack([fock_coefficients(zi, 65) for zi in z]))
        assert_array_equal(F, batched_fock(z, 65, batched_fock(z, 8)))
        assert_array_equal(F[:, :4], batched_fock(z, 4, F))

    def test_tangent_scratch_and_single_eigendecomposition(self):
        z = np.array([-.8+.3j, .6-.4j, 1.1+.7j])
        d = np.array([[.6, .2j, .1], [-.1j, .3, .2j]])
        s = State(z, d)
        model = Pen(g=.01)
        n = int(np.ceil(max(abs(z))**2+14*np.sqrt(max(abs(z))**2+1)+40))
        F = fock_coefficients(z, n)
        T = np.zeros_like(F)
        T[1:] = np.sqrt(np.arange(1, n))[:, None]*F[:-1]
        geometry = overlap(z), F, T
        for reg in (0., 1e-5):
            for constrain in (False, True):
                a, aa = tangent_rate(s, *model.matrices(s), conserve=constrain, shape_regularization=reg)
                import multi_component_exact_factorization.coherent_gaussian.core as core
                with patch.object(core, 'eigh', wraps=core.eigh) as eig:
                    b, bb = tangent_rate(s, *model.matrices(s), conserve=constrain,
                        shape_regularization=reg, geometry=geometry)
                    self.assertEqual(eig.call_count, 1)
                assert_array_equal(a.packed(), b.packed())
                self.assertEqual(aa, bb)
        with self.assertRaises(ValueError):
            tangent_rate(s, *model.matrices(s), geometry=(geometry[0], F[:-1], T[:-1]))

    def test_sparse_pairs_match_native_dense_and_sparse_populations(self):
        rng = np.random.default_rng(3)
        for dof in (1, 2):
            for method in ('corrected', 'density'):
                for sparse in (False, True):
                    x = rng.normal(size=(37, dof))
                    pop = rng.uniform(size=(37, 12))
                    if sparse:
                        pop[:, 3:] = 0
                    pop /= pop.sum(axis=1)[:, None]
                    f = rng.normal(size=(37, 12, dof))
                    args = x, pop, f, np.arange(1, dof+1)*10., np.arange(1, dof+1)*.2
                    a = coupled_terms(*args, method=method)
                    b = sparse_coupled_terms(*args, method=method)
                    assert_array_equal(a[0], b[0])
                    assert_array_equal(a[1], b[1])
                    same_dict(a[2], b[2], atol=0, rtol=0)

    def test_pair_guards_and_threshold_unchanged(self):
        x = np.arange(4, dtype=float)[:, None]
        p = np.ones((4, 3))*.5
        p[:, 2] = 1e-3  # Equality to threshold is inactive, not newly clipped.
        for difference, expect in [(np.zeros(4), (0,0,0)),
            (np.array([-1., -1., 1., 1.]), (1,1,0)),
            (np.array([-1., -1., 1., 1.+1e-8]), (1,1,1))]:
            f = np.zeros((4, 3, 1))
            f[:, 1, 0] = difference
            args = x, p, f, np.array([20.]), np.array([.2])
            a, b = coupled_terms(*args), sparse_coupled_terms(*args)
            assert_array_equal(a[0], b[0])
            assert_array_equal(a[1], b[1])
            same_dict(a[2], b[2], atol=0, rtol=0)
            self.assertEqual(tuple(b[2][k] for k in
                ('q_attempted_directions','q_disabled_directions','q_distant_directions')), expect)

    def test_cached_hamiltonian_and_force_follow_current_R(self):
        for model in ('nonadiabatic', 'rabi'):
            for g in (0., .01):
                for dse in (False, True):
                    c = paper_config(model, 'on', nf=12, nr=32, g=g, dse=dse)
                    e = CachedPOLEngine(c, Settings(ntraj=4))
                    X = np.array([[1.5], [2.], [3.875], [6.]])
                    a = hamiltonian(c, 'pol', X)
                    b = e.hamiltonian(X)
                    assert_array_equal(a[0], b[0])
                    assert_array_equal(a[1], b[1])
                    assert_array_equal(b[0], e.hamiltonian(X, gradient=False))
                    moved = e.hamiltonian(X+.1)[0]
                    self.assertGreater(np.max(abs(moved-b[0])), 1e-5)

    def test_cached_POL_derivatives_and_observables(self):
        rng = np.random.default_rng(57)
        for nf in (2, 4, 12):
            for algorithm in ('ehrenfest', 'ctmqc'):
                c = paper_config('nonadiabatic', 'on', nf=nf, nr=32, dse=True)
                s = Settings(ntraj=8, initial='bare', algorithm=algorithm)
                a, b = Engine(c, s), CachedPOLEngine(c, s)
                state = a.initial()
                state['X'] += 1.7
                state['coeff'] = rng.normal(size=(8, 2*nf))+1j*rng.normal(size=(8, 2*nf))
                state['coeff'] /= np.linalg.norm(state['coeff'], axis=1)[:, None]
                state['integrated_forces'] = rng.normal(size=(8, 2*nf, 1))
                da, ia = a.evaluate(state, state['anchor'])
                db, ib = b.evaluate(state, state['anchor'])
                same_dict(da, db)
                same_dict(ia, ib)
                from multi_component_exact_factorization.pen_ctmqc_2026.core import observables
                same_dict(observables(a, state), observables(b, state))

    def test_gaussian_initial_mixed_rhs_and_guards(self):
        for model in ('nonadiabatic', 'rabi'):
            for K in (1, 2, 4, 8):
                c = paper_config(model, 'off', nf=16, nr=32, g=.01, dse=True)
                s = Settings(ntraj=4, initial='bare')
                a, b = (cls(c, s, K, 1e-5, 1e-6) for cls in (GaussianPOL, OptimizedGaussianPOL))
                y = a.initial()
                assert_allclose(y, b.initial(), atol=1e-14)
                for value in (y, perturbed_state(y, a)):
                    same_dict(a.native_state(value), b.native_state(value))
                    assert_allclose(a.rhs(0, value), b.rhs(0, value), atol=3e-9, rtol=1e-7)
                bad = y.copy().reshape(a.n, a.width)
                bad[0, 2:2+K] = 8
                for e in (a,b):
                    with self.assertRaises(ValueError):
                        e.native_state(bad.ravel())

    def test_accepted_history_reset_and_nuclear_equations(self):
        c = paper_config('nonadiabatic', 'on', nf=8, nr=32, g=.01)
        s = Settings(ntraj=4, initial='bare')
        a, b = (cls(c,s,4,1e-5,1e-6) for cls in (GaussianPOL,OptimizedGaussianPOL))
        y = a.initial()
        b.initial()
        y.reshape(a.n, a.width)[:, 2+3*a.K:] = 3
        one, two = (SimpleNamespace(y=y.copy(), t=0., f=None) for _ in range(2))
        a.accept(one)
        b.accept(two)
        assert_array_equal(one.y, two.y)
        assert_allclose(one.f, two.f, atol=1e-11)
        self.assertEqual(a.history_resets, b.history_resets)
        f = b.rhs(0, two.y).reshape(b.n, b.width)
        state = b.native_state(two.y)
        _, detail = b.engine.evaluate(state, b.anchor)
        assert_array_equal(f[:, 0].real, state['P'][:,0]/c.mass)
        assert_array_equal(f[:, 1].real, (detail['mf_force']+detail['ct_force'])[:,0])
        self.assertGreater(np.max(abs(f[:, 0])), 0.)
        self.assertGreater(np.max(abs(f[:, 1])), 0.)

    def test_metric_scratch_crosses_block_boundary(self):
        c = paper_config('rabi', 'off', nf=8, nr=32, g=.01, dse=False)
        s = Settings(ntraj=129, initial='bare')
        a, b = (cls(c,s,2,1e-5,1e-6) for cls in (GaussianPOL,OptimizedGaussianPOL))
        y = a.initial()
        b.initial()
        assert_array_equal(a.rhs(0,y), b.rhs(0,y))

    def test_main_cli_retains_legacy_option(self):
        import subprocess
        import sys
        help_text = subprocess.check_output([sys.executable, '-m',
            'multi_component_exact_factorization.coherent_gaussian.compare','--help'], text=True)
        self.assertIn('--gaussian-kernel {optimized,legacy}', help_text)


if __name__ == '__main__':
    unittest.main()
