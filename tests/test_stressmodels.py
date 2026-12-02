"""Tests for the stressmodels module."""

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_array_equal

import pastas as ps
from pastas.stressmodels import (
    ChangeModel,
    Constant,
    LinearTrend,
    RechargeModel,
    StepModel,
    StressModel,
    TarsoModel,
    WellModel,
)


@pytest.fixture
def stress_model(ml_sm: ps.Model) -> StressModel:
    """Create basic StressModel for testing."""
    return ml_sm.stressmodels["prec"]


def _component_model(index: pd.Index | None = None) -> ps.Model:
    """Create a model instance that can own stress model components."""
    if index is None:
        index = pd.date_range(start="2000-01-01", periods=365, freq="D")
    obs = pd.Series(np.zeros(len(index)), index=index, name="head")
    return ps.Model(obs)


class TestStressModelBase:
    """Test StressModelBase methods."""

    def test_update_stress(self, stress_model: StressModel) -> None:
        """Test updating stress settings."""
        # Get original frequency
        original_freq = stress_model.stress.settings["freq"]

        # Update to weekly frequency
        stress_model.update_stress(freq="7D")

        # Check if frequency was updated
        assert stress_model.stress.settings["freq"] == "7D"

        # Reset to original frequency
        stress_model.update_stress(freq=original_freq)

    def test_get_stress(self, stress_model: StressModel) -> None:
        """Test getting stress."""
        stress = stress_model.get_stress()
        assert isinstance(stress, pd.Series)
        assert len(stress) > 0

        # Test with time limits
        tmin = "2001-01-01"
        tmax = "2001-12-31"
        stress_limited = stress_model.get_stress(tmin=tmin, tmax=tmax)
        assert stress_limited.index[0] >= pd.Timestamp(tmin)
        assert stress_limited.index[-1] <= pd.Timestamp(tmax)

    def test_freq_deprecated(self, stress_model: StressModel) -> None:
        """Test that the freq attribute raises an AttributeError."""
        with pytest.raises(AttributeError, match="freq"):
            _ = stress_model.freq


class TestStressModel:
    """Test StressModel."""

    def test_init(self, prec: pd.Series) -> None:
        """Test initialization."""
        sm = StressModel(
            model=_component_model(prec.index),
            stress=prec,
            rfunc=ps.Exponential(),
            name="test",
        )
        assert sm.name == "test"
        assert isinstance(sm.rfunc, ps.Exponential)

        # Test with different settings
        sm = StressModel(
            model=_component_model(prec.index),
            stress=prec,
            rfunc=ps.Exponential(),
            name="test",
            settings={"fill_nan": "mean"},
        )
        assert sm.stress.settings["fill_nan"] == "mean"

    def test_simulate(self, stress_model: StressModel) -> None:
        """Test simulate method."""
        # Get parameters
        p = stress_model.parameters.initial.values

        # Run simulation
        sim = stress_model.simulate(p=p)

        # Check results
        assert isinstance(sim, pd.Series)
        assert len(sim) == len(stress_model.stress.series)
        assert not np.isnan(sim).any()

    def test_to_dict(self, stress_model: StressModel) -> None:
        """Test to_dict method."""
        data = stress_model.to_dict()

        # Check required keys
        required_keys = ["class", "rfunc", "name", "up", "stress"]
        for key in required_keys:
            assert key in data

        # Check values
        assert data["name"] == stress_model.name
        assert data["class"] == "StressModel"


class TestStepModel:
    """Test StepModel."""

    def test_init(self) -> None:
        """Test initialization."""
        sm = StepModel(model=_component_model(), tstart="2001-01-01", name="step1")
        assert sm.name == "step1"
        assert sm.tstart == pd.Timestamp("2001-01-01")

        # Check parameters
        assert sm.parameters.shape[0] > 0
        assert f"{sm.name}_tstart" in sm.parameters.index

    def test_simulate(self) -> None:
        """Test simulate method."""
        sm = StepModel(model=_component_model(), tstart="2001-01-01", name="step1")

        # Get parameters
        p = sm.parameters.initial.values

        # Run simulation with wide date range
        tmin = "2000-01-01"
        tmax = "2002-01-01"
        sim = sm.simulate(p=p, tmin=tmin, tmax=tmax, freq="D")

        # Check results
        assert isinstance(sim, pd.Series)
        assert sim.loc[:"2001-01-01"].mean() < sim.loc["2001-01-01":].mean()

        # Values before tstart should be 0, after should approach 1
        assert np.allclose(sim.loc[:"2001-01-01"].iloc[:-1].values, 0)
        assert sim.loc["2001-01-02":].mean() > 0.9


class TestLinearTrend:
    """Test LinearTrend."""

    def test_init(self) -> None:
        """Test initialization."""
        sm = LinearTrend(
            model=_component_model(),
            tstart="2001-01-01",
            tend="2002-01-01",
            name="trend1",
        )
        assert sm.name == "trend1"
        assert sm.tstart == "2001-01-01"
        assert sm.tend == "2002-01-01"

    def test_simulate(self) -> None:
        """Test simulate method."""
        sm = LinearTrend(
            model=_component_model(),
            tstart="2001-01-01",
            tend="2002-01-01",
            name="trend1",
        )

        # Set positive trend
        p = sm.parameters.loc[:, "initial"].to_numpy(copy=True)
        p[0] = 1.0  # Set slope to positive value

        # Run simulation
        tmin = "2000-01-01"
        tmax = "2003-01-01"
        sim = sm.simulate(p=p, tmin=tmin, tmax=tmax, freq="D")

        # Check results
        assert isinstance(sim, pd.Series)

        # No trend before start date
        pre_trend = sim.loc[:"2001-01-01"]
        assert np.allclose(pre_trend.diff().dropna().values, 0)

        # Positive trend during the trend period
        # Exclude the end date as it might transition to the post-trend period
        trend_period = sim.loc["2001-01-01":"2001-12-31"]
        assert (trend_period.diff().dropna() > 0).all()

        # No trend after end date
        post_trend = sim.loc["2002-01-01":]
        assert np.allclose(post_trend.diff().dropna().values, 0)

    def test_deprecated_arguments(self) -> None:
        """Test that deprecated 'start' and 'end' arguments raise warnings."""
        # Test deprecated 'start' argument
        with pytest.warns(FutureWarning, match="start.*deprecated|deprecated.*start"):
            sm = LinearTrend(
                model=_component_model(),
                start="2001-01-01",
                tend="2002-01-01",
                name="trend1",
            )
        assert sm.tstart == "2001-01-01"

        # Test deprecated 'end' argument
        with pytest.warns(FutureWarning, match="end.*deprecated|deprecated.*end"):
            sm = LinearTrend(
                model=_component_model(),
                tstart="2001-01-01",
                end="2002-01-01",
                name="trend1",
            )
        assert sm.tend == "2002-01-01"

        # Test both deprecated arguments
        with pytest.warns(FutureWarning):
            sm = LinearTrend(
                model=_component_model(),
                start="2001-01-01",
                end="2002-01-01",
                name="trend1",
            )
        assert sm.tstart == "2001-01-01"
        assert sm.tend == "2002-01-01"


class TestConstant:
    """Test Constant."""

    def test_init(self) -> None:
        """Test initialization."""
        sm = Constant(model=_component_model(), name="constant", initial=5.0)
        assert sm.name == "constant"
        assert sm.initial == 5.0

        # Check parameter initialization
        assert sm.parameters.loc[f"{sm.name}_d", "initial"] == 5.0

    def test_simulate(self) -> None:
        """Test simulate method."""
        sm = Constant(model=_component_model(), name="constant", initial=5.0)

        # Test simulation (static value)
        result = sm.simulate(p=5.0)
        assert result == 5.0


class TestRechargeModel:
    """Test RechargeModel."""

    def setup_method(self) -> None:
        """Setup for tests."""
        # Create test data
        date_range = pd.date_range(start="2000-01-01", end="2001-12-31", freq="D")

        # Generate synthetic precipitation and evaporation (in mm/day)
        np.random.seed(42)
        self.prec = pd.Series(np.random.gamma(1, 2, len(date_range)), index=date_range)
        self.evap = pd.Series(
            np.random.gamma(0.5, 1, len(date_range)), index=date_range
        )

        # Create temperature data
        self.temp = pd.Series(
            np.sin(np.linspace(0, 4 * np.pi, len(date_range))) * 10
            + 15,  # 10-25°C range
            index=date_range,
        )

    def test_init_linear(self) -> None:
        """Test initialization with Linear recharge model."""
        rm = RechargeModel(
            model=_component_model(self.prec.index),
            prec=self.prec,
            evap=self.evap,
            name="rech1",
            recharge=ps.rch.Linear(),
        )
        assert rm.name == "rech1"
        assert rm.recharge._name == "Linear"
        assert len(rm.stresses) == 2  # prec and evap

    def test_init_flex(self) -> None:
        """Test initialization with FlexModel recharge model."""
        rm = RechargeModel(
            model=_component_model(self.prec.index),
            prec=self.prec,
            evap=self.evap,
            name="rech2",
            recharge=ps.rch.FlexModel(),
        )
        assert rm.name == "rech2"
        assert rm.recharge._name == "FlexModel"

    def test_temperature_required(self) -> None:
        """Test error when temp is required but not provided."""

        # Create recharge model that needs temperature

        with pytest.raises(TypeError) as e:
            RechargeModel(
                model=_component_model(self.prec.index),
                prec=self.prec,
                evap=self.evap,
                name="rech_error",
                recharge=ps.rch.FlexModel(snow=True),
            )
        assert "requires a temperature series" in str(e.value)

    def test_with_temperature(self) -> None:
        """Test initialization with temperature data."""

        # Create recharge model that needs temperature
        rm = RechargeModel(
            model=_component_model(self.prec.index),
            prec=self.prec,
            evap=self.evap,
            name="rech_temp",
            recharge=ps.rch.FlexModel(snow=True),
            temp=self.temp,
            settings=("prec", "evap", None),
            metadata=(None, None, None),
        )

        assert rm.name == "rech_temp"
        assert len(rm.stresses) == 3  # prec, evap, and temp
        assert rm.temp is not None

    def test_get_stress(self) -> None:
        """Test get_stress method."""
        rm = RechargeModel(
            model=_component_model(self.prec.index),
            prec=self.prec,
            evap=self.evap,
            name="rech_stress",
        )

        # Get recharge
        recharge = rm.get_stress()
        assert isinstance(recharge, pd.Series)
        assert len(recharge) == len(self.prec)

        # Get individual stresses
        prec = rm.get_stress(istress=0)
        evap = rm.get_stress(istress=1)

        assert prec.equals(rm.prec.series)
        assert evap.equals(rm.evap.series)


class TestWellModel:
    """Test WellModel."""

    def setup_method(self) -> None:
        """Setup for tests."""
        # Create test data
        date_range = pd.date_range(start="2000-01-01", end="2001-12-31", freq="D")

        # Generate synthetic pumping data
        np.random.seed(42)
        self.well1 = pd.Series(
            np.random.normal(10, 2, len(date_range)), index=date_range, name="well1"
        )
        self.well2 = pd.Series(
            np.random.normal(15, 3, len(date_range)), index=date_range, name="well2"
        )
        self.well3 = pd.Series(
            np.random.normal(8, 1, len(date_range)), index=date_range, name="well3"
        )

        self.distances = [100, 200, 300]  # in meters

    def test_init(self) -> None:
        """Test initialization."""
        wm = WellModel(
            model=_component_model(self.well1.index),
            stress=[self.well1, self.well2, self.well3],
            name="wells",
            distances=self.distances,
        )
        assert wm.name == "wells"
        assert len(wm.stresses) == 3
        assert len(wm.distances) == 3

        # Test with sorting
        wm_sorted = WellModel(
            model=_component_model(self.well1.index),
            stress=[self.well1, self.well2, self.well3],
            name="wells_sorted",
            distances=self.distances,
            sort_wells=True,
        )
        assert wm_sorted.distances.iloc[0] < wm_sorted.distances.iloc[-1]

    def test_init_error(self) -> None:
        """Test error when number of stresses and distances don't match."""
        with pytest.raises(ValueError) as e:
            WellModel(
                model=_component_model(self.well1.index),
                stress=[self.well1, self.well2],
                name="wells_error",
                distances=[100, 200, 300],
            )
        assert (
            "the number of distances must match the number of stresses."
            in str(e.value).lower()
        )

    def test_get_distances(self) -> None:
        """Test get_distances method."""
        wm = WellModel(
            model=_component_model(self.well1.index),
            stress=[self.well1, self.well2, self.well3],
            name="wells_dist",
            distances=self.distances,
            sort_wells=False,  # Keep original order for easier testing
        )

        # Get all distances
        all_distances = wm.get_distances()
        assert len(all_distances) == 3
        assert_array_equal(all_distances.values, self.distances)

        # Get specific distance
        dist1 = wm.get_distances(istress=0)
        assert dist1.iloc[0] == self.distances[0]

        # Get multiple distances
        dist_multi = wm.get_distances(istress=[0, 2])
        assert len(dist_multi) == 2
        assert dist_multi.iloc[0] == self.distances[0]
        assert dist_multi.iloc[1] == self.distances[2]

    def test_simulate(self) -> None:
        """Test simulate method."""
        wm = WellModel(
            model=_component_model(self.well1.index),
            stress=[self.well1, self.well2, self.well3],
            name="wells_sim",
            distances=self.distances,
        )

        # Get parameters
        p = wm.parameters.initial.values

        # Run simulation
        sim = wm.simulate(p=p)

        # Check results
        assert isinstance(sim, pd.Series)
        assert len(sim) == len(self.well1)
        assert sim.name == "wells_sim"
        # Test simulation of individual well
        sim1 = wm.simulate(p=p, istress=0)
        # The individual stress simulation uses the well name instead of the model name
        assert sim1.name == "well1"
        assert len(sim1) == len(self.well1)

    def test_set_stress(self) -> None:
        """Test set_stress method."""
        wm = WellModel(
            model=_component_model(self.well1.index),
            stress=[self.well1, self.well2, self.well3],
            name="wells_set",
            distances=self.distances,
        )

        # Create new stress series
        new_well1 = self.well1 * 2
        new_well2 = self.well2 * 2
        new_well3 = self.well3 * 2

        # Set new stresses
        wm.set_stress([new_well1, new_well2, new_well3])

        # Verify that stresses were updated
        assert wm.stresses[0].series.equals(new_well1)
        assert wm.stresses[1].series.equals(new_well2)
        assert wm.stresses[2].series.equals(new_well3)

        new_well4 = self.well1 * 3
        wm.stress = new_well4
        assert wm.stresses[0].series.equals(new_well4)

    def test_set_stress_error(self) -> None:
        """Test error when setting stress with incorrect number of series."""
        wm = WellModel(
            model=_component_model(self.well1.index),
            stress=[self.well1, self.well2, self.well3],
            name="wells_set_error",
            distances=self.distances,
        )

        new_well1 = self.well1 * 2
        new_well2 = self.well2 * 2

        with pytest.raises(ValueError) as e:
            wm.set_stress([new_well1, new_well2])
        assert (
            "the number of stress time series must match the number of distances."
            in str(e.value).lower()
        )

        new_well3 = (self.well3 * 2).rename("wrong_name")
        with pytest.raises(ValueError) as e:
            wm.set_stress(new_well3)
        assert "when setting a single stress series," in str(e.value).lower()

        new_well4 = (self.well1 * 2).rename("name1")
        new_well5 = (self.well2 * 2).rename("name2")
        new_well6 = (self.well3 * 2).rename("name3")
        with pytest.raises(ValueError) as e:
            wm.set_stress([new_well4, new_well5, new_well6])
        assert (
            "new names of the stress time series were provided that do not match the original names on initialization."
            in str(e.value).lower()
        )

        with pytest.raises(AttributeError) as e:
            wm.stress[0] = new_well1
        assert (
            "cannot set values in stress directly anymore. please use the `set_stress` method."
            in str(e.value).lower()
        )


class TestChangeModel:
    """Test ChangeModel."""

    def test_init(self, prec: pd.Series) -> None:
        """Test initialization."""
        cm = ChangeModel(
            model=_component_model(prec.index),
            stress=prec,
            rfunc1=ps.Exponential(),
            rfunc2=ps.Gamma(),
            name="change",
            tchange="2001-06-01",
        )
        assert cm.name == "change"
        assert cm.tchange == pd.Timestamp("2001-06-01")
        assert cm.rfunc1._name == "Exponential"
        assert cm.rfunc2._name == "Gamma"

    def test_simulate(self, prec: pd.Series) -> None:
        """Test simulate method."""
        cm = ChangeModel(
            model=_component_model(prec.index),
            stress=prec,
            rfunc1=ps.Exponential(),
            rfunc2=ps.Gamma(),
            name="change_sim",
            tchange="2010-06-01",
        )

        # Get parameters
        p = cm.parameters.initial.values

        # Run simulation
        sim = cm.simulate(p=p)

        # Check results
        assert isinstance(sim, pd.Series)
        assert len(sim) == len(prec)
        assert sim.name == "change_sim"

        # The simulation should include weighted contributions from both rfuncs


class TestTarsoModel:
    """Test TarsoModel with model constant and other stressmodels."""

    def test_init_uses_constant_no_d0(
        self, head: pd.Series, prec: pd.Series, evap: pd.Series
    ) -> None:
        """TarsoModel should omit d0 and use the model's constant_d instead."""
        ml = ps.Model(head)
        tm = TarsoModel(ml, prec, evap, name="tarso")

        expected_tm_params = [
            "tarso_A0",
            "tarso_a0",
            "tarso_A1",
            "tarso_a1",
            "tarso_d1",
            "tarso_f",
        ]
        assert list(tm.parameters.index) == expected_tm_params
        assert "tarso_d0" not in ml.parameters.index
        assert "constant_d" in ml.parameters.index
        assert ml.constant is not None

    def test_warning_without_constant_and_del_constant(
        self,
        head: pd.Series,
        prec: pd.Series,
        evap: pd.Series,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """Missing constant or deleting constant should log a warning."""
        with caplog.at_level("WARNING"):
            ml_no_const = ps.Model(head, constant=False)
            TarsoModel(ml_no_const, prec, evap, name="tarso")
        assert any("constant" in rec.message for rec in caplog.records)
        # Should still simulate with d0 = 0.0
        sim = ml_no_const.simulate()
        assert not sim.isna().any()

        caplog.clear()
        ml_const = ps.Model(head, constant=True)
        TarsoModel(ml_const, prec, evap, name="tarso")
        with caplog.at_level("WARNING"):
            ml_const.del_constant()
        assert any("constant" in rec.message for rec in caplog.records)

    def test_multiple_tarsomodels_raises_value_error(
        self, head: pd.Series, prec: pd.Series, evap: pd.Series
    ) -> None:
        """Adding a second TarsoModel raises ValueError without corrupting the model."""
        ml = ps.Model(head)
        TarsoModel(ml, prec, evap, name="tarso1")

        with pytest.raises(ValueError, match="Only one TarsoModel"):
            TarsoModel(ml, prec, evap, name="tarso2")

        assert list(ml.stressmodels.keys()) == ["tarso1"]

        # Replacing the existing TarsoModel with the same name is allowed
        TarsoModel(ml, prec, evap, name="tarso1")
        assert list(ml.stressmodels.keys()) == ["tarso1"]

    def test_fit_constant_false_raises_value_error(
        self, head: pd.Series, prec: pd.Series, evap: pd.Series
    ) -> None:
        """fit_constant=False is invalid when TarsoModel is present."""
        ml = ps.Model(head)
        TarsoModel(ml, prec, evap, name="tarso")

        with pytest.raises(ValueError, match="fit_constant"):
            ml.set_settings(fit_constant=False)

        with pytest.raises(ValueError, match="fit_constant"):
            ml.solve(fit_constant=False, report=False)

    def test_equivalence_with_legacy_tarso(
        self, head: pd.Series, prec: pd.Series, evap: pd.Series
    ) -> None:
        """With only constant_d, TarsoModel + constant matches legacy absolute-head TARSO."""
        ml = ps.Model(head)
        tm = TarsoModel(ml, prec, evap, name="tarso")

        A0, a0, d0, A1, a1, d1, f = 500.0, 100.0, 26.5, 100.0, 20.0, 27.5, -1.0
        p = np.array([A0, a0, A1, a1, d1, f, d0])

        sim = ml.simulate(p=p, return_warmup=True)

        # Reference legacy absolute-head recursion
        stress = tm.get_stress(
            p=np.array([A0, a0, A1, a1, d1, f]),
            tmin=sim.index[0],
            tmax=sim.index[-1],
            freq=ml.settings["freq"],
        ).to_numpy()
        c0, S0 = A0, a0 / A0
        c1, S1 = A1, a1 / A1
        c_e = 1.0 / (1.0 / c0 + 1.0 / c1)
        d_e = (c1 / (c0 + c1)) * d0 + (c0 / (c0 + c1)) * d1
        a_e = S1 * c_e
        h_ref = np.empty(len(stress))
        for i in range(len(stress)):
            if i == 0:
                h0 = (d0 + d1) / 2.0
                high = h0 > d1
                S, a, c, d = (S1, a_e, c_e, d_e) if high else (S0, a0, c0, d0)
            else:
                h0 = h_ref[i - 1]
            exp_a = np.exp(-1.0 / a)
            h_ref[i] = (h0 - d) * exp_a + stress[i] * c * (1.0 - exp_a) + d
            newhigh = h_ref[i] > d1
            if high != newhigh:
                dtdr = (
                    -S * c * np.log((d1 - d - stress[i] * c) / (h0 - d - stress[i] * c))
                )
                high = newhigh
                S, a, c, d = (S1, a_e, c_e, d_e) if high else (S0, a0, c0, d0)
                exp_a = np.exp(-(1.0 - dtdr) / a)
                h_ref[i] = (d1 - d) * exp_a + stress[i] * c * (1.0 - exp_a) + d

        np.testing.assert_allclose(sim.to_numpy(), h_ref, rtol=1e-12, atol=1e-12)

        # Additive identity: constant_d + contribution == simulation
        ml.set_parameter("tarso_A0", initial=A0)
        ml.set_parameter("tarso_a0", initial=a0)
        ml.set_parameter("tarso_A1", initial=A1)
        ml.set_parameter("tarso_a1", initial=a1)
        ml.set_parameter("tarso_d1", initial=d1)
        ml.set_parameter("tarso_f", initial=f)
        ml.set_parameter("constant_d", initial=d0)
        contrib = ml.get_contribution("tarso")
        np.testing.assert_allclose(
            (contrib + d0).to_numpy(),
            ml.simulate().to_numpy(),
            rtol=1e-12,
            atol=1e-12,
        )

    def test_combined_with_other_stressmodels_order_and_physics(
        self, head: pd.Series, prec: pd.Series, evap: pd.Series, step: pd.Series
    ) -> None:
        """TarsoModel works with other stressmodels regardless of insertion order."""
        # Model 1: TarsoModel added FIRST, then StepModel and StressModel
        ml1 = ps.Model(head)
        TarsoModel(ml1, prec, evap, name="tarso")
        StepModel(ml1, tstart="2012-06-01", name="step", rfunc=ps.One())
        StressModel(
            ml1, step, rfunc=ps.Exponential(), name="pump", up=False, settings="well"
        )

        # Model 2: StepModel and StressModel added FIRST, then TarsoModel
        ml2 = ps.Model(head)
        StepModel(ml2, tstart="2012-06-01", name="step", rfunc=ps.One())
        StressModel(
            ml2, step, rfunc=ps.Exponential(), name="pump", up=False, settings="well"
        )
        TarsoModel(ml2, prec, evap, name="tarso")

        # Set identical parameters on both models
        params = {
            "tarso_A0": 500.0,
            "tarso_a0": 100.0,
            "tarso_A1": 100.0,
            "tarso_a1": 20.0,
            "tarso_d1": 27.5,
            "tarso_f": -1.0,
            "step_A": -0.5,
            "pump_A": -0.4,
            "pump_a": 30.0,
            "constant_d": 27.0,
        }
        for ml in (ml1, ml2):
            for pname, val in params.items():
                ml.set_parameter(pname, initial=val)

        sim1 = ml1.simulate()
        sim2 = ml2.simulate()
        np.testing.assert_allclose(sim1.to_numpy(), sim2.to_numpy(), rtol=1e-12)

        # Additive identity: constant + sum(contributions) == sim
        contribs1 = ml1.get_contributions(split=False)
        total1 = sum(contribs1) + params["constant_d"]
        np.testing.assert_allclose(total1.to_numpy(), sim1.to_numpy(), rtol=1e-12)

        # Verify steady-state nonlinear attenuation above threshold vs below threshold
        # Constant recharge r0=0.002 m/d, c0=500 -> u_lin=1.0 m
        # Above threshold (d0=27.0, d1=27.2, step=-0.2):
        #   head change from step should be (c1 / (c0 + c1)) * (-0.2) = (100/600)*(-0.2)
        idx = pd.date_range("2000-01-01", "2020-12-31", freq="D")
        const_prec = pd.Series(0.002, index=idx, name="prec")
        const_evap = pd.Series(0.0, index=idx, name="evap")
        obs = pd.Series(27.5, index=idx, name="head")

        def _steady_head(d1_val: float, step_val: float) -> float:
            m = ps.Model(obs)
            TarsoModel(m, const_prec, const_evap, name="tarso", dmin=20.0, dmax=40.0)
            StepModel(m, tstart="2005-01-01", name="step", rfunc=ps.One())
            m.set_parameter("tarso_A0", initial=500.0)
            m.set_parameter("tarso_a0", initial=50.0)
            m.set_parameter("tarso_A1", initial=100.0)
            m.set_parameter("tarso_a1", initial=10.0)
            m.set_parameter("tarso_d1", initial=d1_val)
            m.set_parameter("tarso_f", initial=-1.0)
            m.set_parameter("step_A", initial=step_val)
            m.set_parameter("constant_d", initial=27.0)
            return float(m.simulate(tmin="2015-01-01", tmax="2020-12-31").iloc[-1])

        # Below threshold (d1 = 35.0): full step effect (-0.2)
        dh_below = _steady_head(35.0, -0.2) - _steady_head(35.0, 0.0)
        np.testing.assert_allclose(dh_below, -0.2, atol=1e-6)

        # Above threshold (d1 = 27.2): attenuated by c1 / (c0 + c1) = 100 / 600
        dh_above = _steady_head(27.2, -0.2) - _steady_head(27.2, 0.0)
        np.testing.assert_allclose(dh_above, -0.2 * (100.0 / 600.0), atol=1e-6)

    def test_solve_with_other_stressmodels_and_cache_jacobian(
        self, head: pd.Series, prec: pd.Series, evap: pd.Series
    ) -> None:
        """Cache must not return stale TarsoModel results when base parameters change."""
        ml = ps.Model(head)
        TarsoModel(ml, prec, evap, name="tarso")
        StepModel(ml, tstart="2012-06-01", name="step", rfunc=ps.One())
        ml.set_parameter("tarso_d1", initial=float(head.quantile(0.6)))
        ml.set_parameter("step_A", initial=-0.2)

        p_base = ml.get_parameters()

        # Perturb constant_d and step_A with cache ON vs OFF and ensure identical sims
        for pname in ("constant_d", "step_A"):
            idx_p = ml.parameters.index.get_loc(pname)
            p_pert = p_base.copy()
            p_pert[idx_p] += 0.1
            with ps.temporarily_enable_cache():
                s_base_cached = ml.simulate(p=p_base)
                s_pert_cached = ml.simulate(p=p_pert)
            with ps.temporarily_disable_cache():
                s_base_nocache = ml.simulate(p=p_base)
                s_pert_nocache = ml.simulate(p=p_pert)
            np.testing.assert_allclose(s_base_cached, s_base_nocache, rtol=1e-12)
            np.testing.assert_allclose(s_pert_cached, s_pert_nocache, rtol=1e-12)
            # Perturbing constant_d / step_A must actually change total simulation
            assert not np.allclose(s_base_cached, s_pert_cached)

        # Solve model end-to-end and verify responses and copy/round-trip
        ml.solve(report=False)
        assert not ml.simulate().isna().any()
        sr = ml.get_step_response("tarso")
        assert isinstance(sr, pd.DataFrame)
        assert list(sr.columns) == ["tarso_rf0", "tarso_rf1"]

        ml_copy = ml.copy()
        np.testing.assert_allclose(
            ml.simulate().to_numpy(), ml_copy.simulate().to_numpy(), rtol=1e-12
        )

    def test_get_responses_with_flex_recharge(
        self, head: pd.Series, prec: pd.Series, evap: pd.Series
    ) -> None:
        """_get_responses should unpack cleanly when recharge has > 1 parameter."""
        ml = ps.Model(head)
        TarsoModel(ml, prec, evap, recharge=ps.rch.FlexModel(), name="tarso")
        sr = ml.get_step_response("tarso")
        assert isinstance(sr, pd.DataFrame)
        assert list(sr.columns) == ["tarso_rf0", "tarso_rf1"]

    def test_load_legacy_pas_file_migrates_d0_to_constant(
        self, head: pd.Series, prec: pd.Series, evap: pd.Series, tmp_path
    ) -> None:
        """Loading a legacy TarsoModel .pas file migrates tarso_d0 to constant_d."""
        ml_ref = ps.Model(head)
        TarsoModel(ml_ref, prec, evap, name="tarso")
        ml_ref.set_parameter("constant_d", initial=26.5)

        # Build a legacy-format .pas file (no constant, tarso_d0 parameter instead)
        data = ml_ref.to_dict()
        data.pop("constant", None)
        params = data["parameters"].copy().rename(index={"constant_d": "tarso_d0"})
        params.at["tarso_d0", "name"] = "tarso"
        data["parameters"] = params

        legacy_file = tmp_path / "legacy_tarso.pas"
        ps.io.base.dump(legacy_file, data)

        ml = ps.io.load(legacy_file)
        assert ml.constant is not None
        assert "constant_d" in ml.parameters.index
        assert "tarso_d0" not in ml.parameters.index
        np.testing.assert_allclose(ml.parameters.at["constant_d", "initial"], 26.5)

        # Simulation and contribution should match reference and obey additive identity
        sim = ml.simulate()
        contrib = ml.get_contribution("tarso")
        np.testing.assert_allclose(
            sim.to_numpy(), ml_ref.simulate().to_numpy(), rtol=1e-12
        )
        np.testing.assert_allclose(
            (contrib + 26.5).to_numpy(), sim.to_numpy(), rtol=1e-12
        )

        # Round-trip save & reload in new format
        out_file = tmp_path / "tarso_v2.pas"
        ml.to_file(out_file)
        ml_reloaded = ps.io.load(out_file)
        np.testing.assert_allclose(
            sim.to_numpy(), ml_reloaded.simulate().to_numpy(), rtol=1e-12
        )
