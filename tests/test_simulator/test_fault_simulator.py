"""Smoke tests for the fault simulator."""
import pytest
import numpy as np
import pandas as pd
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from pump_fault_lib.config import FaultType, SimulatorConfig
from pump_fault_lib.simulator.fault_simulator import FaultSimulator


def make_sim(years=0.1):
    cfg = SimulatorConfig(duration_years=years, seed=0)
    return FaultSimulator(sim_config=cfg)


def test_healthy_generates_dataframe():
    df = make_sim().generate()
    assert isinstance(df, pd.DataFrame)
    assert len(df) > 0
    assert "vib_de_kurtosis" in df.columns
    assert "fault_type" in df.columns
    assert (df["fault_type"] == "healthy").all()


def test_bearing_inner_fault_elevates_kurtosis():
    sim = make_sim(years=0.5)
    sim.add_fault(FaultType.BEARING_INNER, onset_year=0.1)
    df = sim.generate()
    healthy = df[df["fault_type"] == "healthy"]["vib_de_kurtosis"].mean()
    faulted = df[df["fault_type"] == "bearing_inner"]["vib_de_kurtosis"].mean()
    assert faulted > healthy, f"Expected kurtosis elevation, got {faulted:.2f} vs {healthy:.2f}"


def test_cavitation_reduces_efficiency():
    sim = make_sim(years=0.5)
    sim.add_fault(FaultType.CAVITATION, onset_year=0.1)
    df = sim.generate()
    healthy_eta = df[df["fault_type"] == "healthy"]["hydraulic_efficiency"].mean()
    fault_eta = df[df["fault_type"] == "cavitation"]["hydraulic_efficiency"].mean()
    assert fault_eta < healthy_eta


def test_weibull_severity_monotone():
    from pump_fault_lib.simulator.degradation_models import FAULT_DEGRADATION
    params = FAULT_DEGRADATION[FaultType.BEARING_INNER]
    t = np.linspace(0, 5000, 1000)
    s = params.severity(t)
    assert np.all(np.diff(s) >= -1e-9), "Severity should be monotonically non-decreasing"
    assert s[0] == pytest.approx(0.0, abs=1e-3)
    assert 0.9 < s[-1] <= 1.0


def test_affinity_residuals_healthy():
    from pump_fault_lib.physics.affinity_laws import AffinityResiduals
    r = AffinityResiduals.compute(Q=120, H=45, P=22, N=1480, Q_r=120, H_r=45, P_r=22, N_r=1480)
    assert abs(r.r_Q) < 1e-9
    assert abs(r.r_H) < 1e-9
    assert abs(r.r_P) < 1e-9


def test_bearing_frequencies():
    from pump_fault_lib.physics.bearing_kinematics import bearing_fault_frequencies
    bf = bearing_fault_frequencies(1480, 9, 0.01588, 0.0656, 0.0)
    assert bf.bpfi > bf.bpfo > 0
    assert bf.bsf > 0
    assert bf.ftf > 0
