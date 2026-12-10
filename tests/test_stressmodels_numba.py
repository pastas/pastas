"""Tests for numba-accelerated functions in stressmodels.py."""

import numpy as np

from pastas.stressmodels import TarsoModel


class TestTarsoModelNumba:
    """Test the numba-accelerated tarso function in TarsoModel."""

    def setup_method(self) -> None:
        """Setup for tests."""
        # Create test data for recharge input
        np.random.seed(42)  # For reproducibility
        self.npoints = 100
        self.r = np.random.normal(1, 0.5, self.npoints)  # Simple recharge series

    def test_tarso_py_func(self) -> None:
        """Test the Python implementation of the tarso function."""
        # Access the Python version directly via py_func attribute
        tarso_py_func = TarsoModel.tarso.py_func

        # Parameters (A0, a0, A1, a1, d1) and constant base d0 = 4.0
        p = np.array([0.9, 10.0, 0.8, 15.0, 6.0])
        base = np.full(self.npoints, 4.0)
        dt = 1.0

        # Call the Python function directly
        result = tarso_py_func(p, self.r, dt, base)
        head = base + result

        # Check basic properties
        assert len(result) == len(self.r)
        assert not np.isnan(result).any()

        # Total head should be bounded by drainage levels plus some margin
        assert np.all(head >= 4.0 - 1)  # Near or above d0
        assert np.all(head <= p[4] + 1)  # Near or below d1

        # Numba-compiled version should match py_func
        result_njit = TarsoModel.tarso(p, self.r, dt, base)
        np.testing.assert_allclose(result_njit, result)

    def test_tarso_default_base_none(self) -> None:
        """Test tarso function with base=None (equivalent to base=0)."""
        p = np.array([0.9, 10.0, 0.8, 15.0, 2.0])
        dt = 1.0
        res_none = TarsoModel.tarso(p, self.r, dt)
        res_zero = TarsoModel.tarso(p, self.r, dt, np.zeros(self.npoints))
        np.testing.assert_allclose(res_none, res_zero)

    def test_tarso_parameter_variations(self) -> None:
        """Test tarso function with different parameter values."""
        tarso_py_func = TarsoModel.tarso.py_func
        dt = 1.0

        # Test different parameter combinations: (A0, a0, A1, a1, d1), d0
        test_cases = [
            # Different drainage level scenarios
            (np.array([0.8, 10.0, 0.7, 12.0, 4.0]), 2.0),  # Lower drainage levels
            (np.array([0.9, 15.0, 0.8, 20.0, 8.0]), 6.0),  # Higher drainage levels
            (np.array([0.9, 10.0, 0.8, 15.0, 4.5]), 4.0),  # Close drainage levels
            # Different response characteristics
            (np.array([0.5, 5.0, 0.4, 7.0, 6.0]), 4.0),  # Faster response
            (np.array([1.5, 25.0, 1.3, 30.0, 6.0]), 4.0),  # Slower response
        ]

        for p, d0 in test_cases:
            base = np.full(self.npoints, d0)
            result = tarso_py_func(p, self.r, dt, base)
            head = base + result

            # Basic checks for each parameter set
            assert len(result) == len(self.r)
            assert not np.isnan(result).any()

            # Results should generally be bounded by drainage levels
            assert np.all(head >= d0 - 2)
            assert np.all(head <= p[4] + 2)

    def test_tarso_dt_variations(self) -> None:
        """Test tarso function with different time step values."""
        tarso_py_func = TarsoModel.tarso.py_func
        p = np.array([0.9, 10.0, 0.8, 15.0, 6.0])
        base = np.full(self.npoints, 4.0)

        # Test different dt values
        for dt in [0.1, 0.5, 1.0, 2.0, 5.0]:
            result = tarso_py_func(p, self.r, dt, base)

            # Basic checks
            assert len(result) == len(self.r)
            assert not np.isnan(result).any()

    def test_tarso_varying_base_and_complex_step(self) -> None:
        """Test tarso with time-varying base (including step jump) and complex inputs."""
        p = np.array([0.9, 10.0, 0.4, 5.0, 5.0])
        dt = 1.0
        base = np.full(self.npoints, 4.0)
        base[40:] = 5.5  # Jump above threshold d1

        res = TarsoModel.tarso(p, self.r, dt, base)
        assert not np.isnan(res).any()
        assert np.all(np.isfinite(res))

        # Complex-step perturbation on base should match central finite differences
        eps = 1e-20
        base_c = base.astype(np.complex128) + 1j * eps
        res_c = TarsoModel.tarso(p, self.r, dt, base_c)
        assert np.iscomplexobj(res_c)
        np.testing.assert_allclose(res_c.real, res)
        assert not np.isnan(res_c.imag).any()

        # Verify complex-step derivative matches finite differences when db varies
        eps_fd = 1e-7
        slope = np.linspace(0.0, 1.0, self.npoints)
        res_plus = TarsoModel.tarso(p, self.r, dt, base + eps_fd * slope)
        res_minus = TarsoModel.tarso(p, self.r, dt, base - eps_fd * slope)
        fd_deriv = (res_plus - res_minus) / (2 * eps_fd)
        cs_deriv = (
            TarsoModel.tarso(
                p, self.r, dt, base.astype(np.complex128) + 1j * eps * slope
            ).imag
            / eps
        )
        np.testing.assert_allclose(cs_deriv, fd_deriv, rtol=1e-6, atol=1e-8)

        # Numba and pure Python py_func must match with varying base
        res_py = TarsoModel.tarso.py_func(p, self.r, dt, base)
        np.testing.assert_allclose(res, res_py, rtol=1e-12)

    def test_tarso_no_step_overshoot_or_double_filtering(self) -> None:
        """Changes in base above d1 scale by f_A without overshoot or double-filtering."""
        A0, a0, A1, a1, d1 = 500.0, 100.0, 100.0, 20.0, 1.0
        f_A = A1 / (A0 + A1)  # 1/6
        p = np.array([A0, a0, A1, a1, d1])
        dt = 1.0

        # Constant recharge keeping head strictly above d1 in steady state:
        # h_ss = d1 + c_e * (r - (d1 - d0) / c0) = 1.0 + (500/6) * (0.004 - 0.002) = 7/6
        n = 400
        r = np.full(n, 0.004)
        base = np.zeros(n)
        step_size = 0.6
        base[250:] = step_size

        u_step = TarsoModel.tarso(p, r, dt, base)
        u_ref = TarsoModel.tarso(p, r, dt, np.zeros(n))
        dh = (base + u_step) - u_ref

        # Before step: identical
        np.testing.assert_allclose(dh[:250], 0.0, atol=1e-12)
        # On the step day and every day after: exact immediate f_A * step_size (no overshoot)
        np.testing.assert_allclose(dh[250:], f_A * step_size, rtol=1e-10, atol=1e-10)

        # Fast exponential base (a_w = 5 << a0 = 100) above d1: exact f_A * b(t), no overshoot
        t = np.arange(n, dtype=float)
        base_fast = np.where(t >= 250, 0.6 * (1.0 - np.exp(-(t - 250) / 5.0)), 0.0)
        u_fast = TarsoModel.tarso(p, r, dt, base_fast)
        dh_fast = (base_fast + u_fast) - u_ref
        np.testing.assert_allclose(dh_fast[250:], f_A * base_fast[250:], atol=1e-10)

        # Step crossing upward across d1 from below: linear up to d1, f_A above d1
        r_low = np.full(n, 0.001)  # steady state h = 0.5 < d1 = 1.0
        base_cross = np.zeros(n)
        base_cross[300:] = 0.8  # unconstrained jump 0.5 -> 1.3 (0.3 above d1)
        u_cross = TarsoModel.tarso(p, r_low, dt, base_cross)
        h_cross = base_cross + u_cross
        # Immediately on day 300 (before recharge decay), h_0 = 1.0 + f_A * 0.3 = 1.05;
        # head must stay strictly <= 1.05 (no overshoot to 1.3)
        assert h_cross[300] < 1.06
        assert h_cross[300] > 1.02
