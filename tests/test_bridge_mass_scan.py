import argparse
import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from multi_component_exact_factorization import born_huang, core, spectral_tdse
from multi_component_exact_factorization_discrete_gpu import bridge_mass_scan as scan


class BridgeMassTests(unittest.TestCase):
    def test_only_mass_changes_and_width_follows_it(self):
        parser = argparse.ArgumentParser()
        core.add_model_arguments(parser)
        baseline = None
        for case, sigma in (("proton", .3208418789467482),
                            ("muon", .5538450009147302),
                            ("positron", 2.100193065866162)):
            args = parser.parse_args(scan.model_args(case))
            self.assertEqual((args.nx, args.nq, args.nR), (359, 750, 350))
            self.assertEqual((args.heavy_mass, args.proton_force_constant,
                              args.heavy_force_constant), (12000., .01285, .06))
            params = vars(args).copy()
            mass = params.pop("proton_mass")
            if baseline is None:
                baseline = params
            self.assertEqual(params, baseline)
            args.nx, args.nq, args.nR = 15, 48, 8
            model = core.build_model(args)
            tx, tq, tR = spectral_tdse.spectral_kinetic_energies(model)
            if case == "proton":
                reference = model
                basis = born_huang.build_born_huang_basis(reference, 2)
                tx0, tq0, tR0 = tx, tq, tR
            np.testing.assert_array_equal(model.potential, reference.potential)
            np.testing.assert_array_equal(tx, tx0)
            np.testing.assert_array_equal(tR, tR0)
            np.testing.assert_allclose(tq*mass, tq0*1836)
            _, lam, chi = born_huang.initial_born_huang_factors(model, args, basis)
            self.assertAlmostEqual(args.proton_sigma, sigma)
            self.assertAlmostEqual(scan.initial_packet(case)["sigma_q"], sigma)
            if case == "proton":
                chi0 = chi
            np.testing.assert_array_equal(chi, chi0)
            psi = basis.states[1]*lam*chi
            dt = scan.schedule(case, True, False)[0]
            step = spectral_tdse.split_step_numpy(psi, dt, model)
            self.assertAlmostEqual(spectral_tdse.spectral_energy_numpy(step, model)["norm"], 1.)
            np.testing.assert_allclose(spectral_tdse.split_step_numpy(step, -dt, model),
                                       psi, atol=2e-14)

    def test_initial_pole_is_not_silently_smoothed(self):
        packet = scan.initial_packet("positron")
        self.assertAlmostEqual(packet["P_left"], .004345812676065221)
        self.assertGreater(packet["P_edge5"], 2e-5)
        self.assertTrue(np.all(np.diff(packet["left_repulsion_Ha"]) > .008))
        self.assertLess(scan.initial_packet("muon")["P_left"], 1e-20)

    def test_matching_pilot_clocks(self):
        for case in scan.MASSES:
            clocks = [scan.schedule(case, True, half) for half in (False, True)]
            t1, t2 = [np.arange(0, n+1, k)*dt for dt, k, n in clocks]
            self.assertEqual(len(t1), 5)
            np.testing.assert_array_equal(t1, t2)
            self.assertEqual(clocks[1][0], clocks[0][0]/2)
        self.assertEqual(scan.schedule("proton", False, False, 100), (.025, 400, 165365))

    def test_dry_run_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(scan.subprocess, "run") as run:
            out = Path(tmp)/"results"/"20261231"/"mass"
            flags = ["--out", str(out), "--case", "positron"]
            with contextlib.redirect_stdout(io.StringIO()):
                scan.main(["pilot", *flags, "--dry-run"])
                self.assertFalse(out.exists())
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    scan.main(["run", *flags, "--end-fs", "1"])
                (out/"positron"/"pilot").mkdir(parents=True)
                with self.assertRaises(FileExistsError):
                    scan.main(["pilot", *flags])
            run.assert_not_called()

    def test_pilot_metrics_and_mismatched_fields(self):
        clock = scan.schedule("muon", True, False)
        dt, stride, steps = clock
        t = np.arange(0, steps+1, stride)*dt/core.AU_PER_FS
        q = np.linspace(-12.012, 11.988, 750, endpoint=False)
        sigma = scan.initial_packet("muon")["sigma_q"]
        density = abs(core.normalized_gaussian(q, .032, -4., sigma))**2
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            z = np.zeros_like(t)
            np.savez(root/scan.ARCHIVE, q=q, R=np.arange(2), times_fs=t,
                     propagation_completed=True, tdse_wavefunction_bo_truncated=False,
                     bo_states_count=2, proton_density=np.tile(density, (5, 1)),
                     heavy_density=np.full((5, 2), .5), norm=z+1, energy=t,
                     outer_probability_q=z, outer_probability_R=z,
                     fixed_center_crossing_q_left=z, bo_truncation_loss=z+.01)
            fields = dict(q=q, R=np.arange(2), gauge="positive_density_marginals",
                          factorization_residual=z)
            np.savez(root/scan.FIELDS, times_fs=t, **fields)
            row, p = scan.diagnostics(root, "muon", clock, 2)
            self.assertAlmostEqual(row["max_dE_Ha"], t[-1])
            self.assertEqual(row["max_BO_loss"], .01)
            other = dict(p, R=p["R"]+[.1, -.1])
            self.assertAlmostEqual(scan.pilot_comparison(p, other)["max_TV_R"], .1)
            np.savez(root/scan.FIELDS, times_fs=t+.01, **fields)
            with self.assertRaises(AssertionError):
                scan.diagnostics(root, "muon", clock, 2)
