"""Regression tests for planning, conservation and controller performance."""
from dataclasses import replace
import math
from pathlib import Path

import numpy as np
import pytest

from config import Config
from gcode import parse_gcode, load_gcode
from planner import plan, junction_speed
from extruder import Plant
from controllers import simulate
from deposition import deposit, metrics
from run_demo import drift_metrics, settled_straight_mask

ROOT = Path(__file__).resolve().parents[1]


def test_parser():
    segments = parse_gcode("""
        G90 ; absolute default
        M3
        G1 X12 Y4 F3600 ; feed mm/min
        G91
        G1 X3 Y-4
        G0 X5 F7200
        G90
        G1 X30 F1800
        M5
        G1 Y5
        M3
        G1 X31
        M5
        M3
        G1 X32
    """)
    assert [s.end for s in segments] == [(12,4),(15,0),(20,0),(30,0),(30,5),(31,5),(32,5)]
    assert [s.feed for s in segments] == [60,60,120,30,30,30,30]
    assert [s.extrude for s in segments] == [True,True,False,True,False,True,True]
    assert segments[0].sequence == segments[1].sequence
    assert segments[-1].sequence != segments[-2].sequence
    assert parse_gcode("M3\nG1 X1")[0].start == (0,0)


@pytest.fixture(scope="module")
def case():
    cfg = Config()
    segments = load_gcode(ROOT/"examples/part.gcode")
    return cfg, plan(segments,cfg)


def test_planner(case):
    cfg,m = case
    assert np.allclose(np.diff(m.t), cfg.dt)
    assert m.s[-1] == pytest.approx(sum(s.length for s in m.segments))
    assert sum(s.length for s in m.segments if s.extrude) == pytest.approx(1870)
    assert np.all(np.diff(m.s) >= -1e-9)
    assert np.max(np.abs(np.diff(m.v)))/cfg.dt <= cfg.a_max + 1e-6
    for i, seg in enumerate(m.segments):
        assert np.max(m.v[m.segment == i]) <= seg.feed + 1e-8
        if not seg.extrude:
            assert m.junctions[i] == m.junctions[i+1] == 0
    starts = np.flatnonzero(m.extrude & ~np.r_[False,m.extrude[:-1]])
    ends = np.flatnonzero(~m.extrude & np.r_[False,m.extrude[:-1]])
    assert np.all(m.v[starts] == 0)
    assert np.all(m.v[ends] == 0)
    expected = math.sqrt(cfg.a_max*cfg.junction_deviation*math.sin(math.pi/4)/(1-math.sin(math.pi/4)))
    assert junction_speed(*m.segments[:2],cfg) == pytest.approx(expected)
    assert m.junctions[1] == pytest.approx(expected)
    assert m.x[-1] == 200 and m.y[-1] == 145


def test_plant_exact_step_and_resistance_jump():
    cfg = Config()
    screw = 2.0
    plant = Plant(cfg, n=screw)
    for i in range(1,2001):
        plant.step(screw,cfg.R)
        equilibrium = cfg.V_rev*screw*cfg.R_slip/(cfg.R+cfg.R_slip)
        expected = equilibrium*(1-np.exp(-i*cfg.dt/cfg.tau_flow))
        assert plant.q == pytest.approx(expected, rel=1e-11, abs=1e-10)
        assert plant.p == pytest.approx(cfg.R*plant.q)
    pressure_before = plant.p
    new_R = cfg.R*cfg.drift_factor
    parallel_R = 1/(1/new_R+1/cfg.R_slip)
    plant.step(screw,new_R)
    p_eq = parallel_R*cfg.V_rev*screw
    expected_pressure = p_eq+(pressure_before-p_eq)*math.exp(-cfg.dt/(parallel_R*cfg.C))
    assert plant.p == pytest.approx(expected_pressure)
    assert plant.q == pytest.approx(expected_pressure/new_R)


def test_plant_steady_state_slip():
    cfg = Config()
    screw = 2.0
    plant = Plant(cfg, n=screw)
    flows = []
    for resistance in (cfg.R, cfg.R*cfg.drift_factor):
        for _ in range(round(15/cfg.dt)):
            plant.step(screw,resistance)
        expected = cfg.V_rev*screw*cfg.R_slip/(resistance+cfg.R_slip)
        assert plant.q == pytest.approx(expected, rel=1e-8)
        assert plant.q_screw == pytest.approx(plant.q, rel=1e-8)
        assert plant.p == pytest.approx(resistance*plant.q)
        flows.append(plant.q)
    assert .10 <= 1-flows[0]/(cfg.V_rev*screw) <= .15
    assert flows[1] < flows[0]


@pytest.fixture(scope="module")
def nominal(case):
    cfg,m = case
    return {s:simulate(m,cfg,s) for s in "ABCD"}


@pytest.mark.parametrize("strategy", list("ABCD"))
def test_mass_conservation_and_limits(case, nominal, strategy):
    cfg,m = case
    r=nominal[strategy]
    b=deposit(m,r,cfg)
    assert b.total == pytest.approx(r.q.sum()*cfg.dt, rel=.001)
    assert b.volume.sum()+b.stringing+b.unassigned == pytest.approx(b.total)
    assert b.ooze == pytest.approx(b.stringing+b.stationary_off)
    assert np.all(r.q >= 0)
    assert np.max(np.abs(r.n)) <= cfg.n_max+1e-9
    assert np.max(np.abs(r.cmd)) <= cfg.n_max+1e-9
    assert np.max(np.abs(np.diff(r.n)))/cfg.dt <= cfg.ndot_max+1e-8
    assert np.max(np.abs(np.diff(r.cmd)))/cfg.dt <= cfg.ndot_max+1e-8


def test_advance(case,nominal):
    cfg,m=case
    values = {s:metrics(deposit(m,r,cfg),cfg) for s,r in nominal.items()}
    assert values["C"]["rmse"] < .25*values["B"]["rmse"]
    assert values["C"]["rmse"] < .25*values["A"]["rmse"]
    assert values["C"]["ooze"] < values["B"]["ooze"]
    assert values["C"]["corner_overfill"] < values["B"]["corner_overfill"]
    # Retraction is a real option: no special pulse when disabled.
    from controllers import feedforward
    no_retract = replace(cfg, retract=False)
    _, c0 = feedforward(m,no_retract,"C")
    _, c1 = feedforward(m,cfg,"C")
    assert not np.array_equal(c0,c1)


def test_adaptive_drift(case):
    cfg,m=case
    c,d = (simulate(m,cfg,s,drift=True) for s in "CD")
    bc,bd = deposit(m,c,cfg),deposit(m,d,cfg)
    _, c_settled, _ = drift_metrics(bc,m,c,cfg)
    _, d_settled, _ = drift_metrics(bd,m,d,cfg)
    # All moving path bins include transient corners and sequence ends.
    assert abs(d_settled[0]) < 2
    assert abs(c_settled[0]) > abs(d_settled[0])*2
    assert d_settled[1] < .6*c_settled[1]
    assert d_settled[2] < c_settled[2]
    settled = m.extrude & (m.t >= m.t[d.drift_index]+cfg.drift_settle)
    assert np.median(np.abs(d.r_est[settled]/d.resistance[settled]-1)) < .02


def test_drift_straight_segment_dosing(case):
    cfg,m = case
    errors = {}
    for s in "CD":
        r = simulate(m,cfg,s,drift=True)
        b = deposit(m,r,cfg)
        mask = settled_straight_mask(b,m,r,cfg)
        assert np.any(mask)
        assert not np.any(b.corner[mask])
        assert np.all(b.local_s[mask] >= 15)
        assert np.all((b.sequence_length-b.local_s)[mask] >= 15)
        assert np.all(b.path_s[mask] >= m.s[r.drift_index+round(cfg.drift_settle/cfg.dt)])
        _, _, straight = drift_metrics(b,m,r,cfg)
        errors[s] = straight[0]
    assert errors["C"] < -2
    assert abs(errors["D"]) < 1


def test_drift_constant_speed_equilibrium():
    """A long straight isolates true steady dosing from corner transients."""
    cfg = Config()
    m = plan(parse_gcode("M3\nG1 X3000 F3600\nM5"),cfg)
    errors = {}
    for s in "CD":
        r = simulate(m,cfg,s,drift=True)
        mask = m.extrude & (m.t >= m.t[r.drift_index]+15) & (m.v >= 59.9)
        errors[s] = np.mean(r.q[mask]/r.target[mask]-1)
    expected = (cfg.R+cfg.R_slip)/(cfg.R*cfg.drift_factor+cfg.R_slip)-1
    assert errors["C"] == pytest.approx(expected, abs=1e-5)
    assert errors["C"] < -.02
    assert abs(errors["D"]) < .01


def test_planner_short_segments_and_reversal():
    """Tick rounding must not break shared junction speeds on tiny moves."""
    cfg = Config()
    segments = parse_gcode("M3\nG1 X30\nG1 X30.0001\nG1 X30.0002\nG1 X31\nG1 X30.8\nM5\nG0 Y.0001")
    m = plan(segments,cfg)
    assert m.s[-1] == pytest.approx(sum(s.length for s in segments))
    assert np.min(np.diff(m.s)) >= -1e-9
    assert np.max(np.abs(np.diff(m.v)))/cfg.dt <= cfg.a_max+1e-6
    assert m.junctions[4] == 0
    assert m.junctions[5] == 0
