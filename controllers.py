"""Feedforward and pressure-based estimated-flow PI control."""
from dataclasses import dataclass
import math
import numpy as np
from scipy.ndimage import gaussian_filter1d
from config import Config
from planner import Motion
from extruder import Plant, resistance_profile


@dataclass
class Run:
    strategy: str
    target: np.ndarray
    cmd: np.ndarray
    n: np.ndarray
    q: np.ndarray
    p: np.ndarray
    p_meas: np.ndarray
    q_est: np.ndarray
    r_est: np.ndarray
    resistance: np.ndarray
    drift_index: int | None
    amplitude_limited: int
    slew_limited: int


def feedforward(motion: Motion, cfg: Config, strategy: str,
                tau_model: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    target = cfg.area * motion.v * motion.extrude
    if strategy == "A":
        # Calibrate at nominal cruise speed, so A is naive about motion,
        # not intentionally under-dosed by ignoring known nominal slip.
        return target, cfg.area*cfg.print_feed*cfg.slip_gain/cfg.V_rev*motion.extrude
    if strategy == "B":
        return target, target*cfg.slip_gain/cfg.V_rev
    tau = cfg.tau_flow if tau_model is None else tau_model
    # The trajectory is known before printing. Smooth the inverse slightly
    # to avoid asking for instantaneous screw-speed jumps at trapezoid edges.
    desired = cfg.slip_gain*(target + tau*np.gradient(target, cfg.dt))/cfg.V_rev
    if cfg.retract:
        stops = np.flatnonzero(motion.extrude[:-1] & ~motion.extrude[1:])+1
        for i in stops:
            end = min(i+round(cfg.retract_time/cfg.dt), len(desired))
            desired[i:end] = -cfg.retract_speed
    desired = gaussian_filter1d(desired, cfg.command_smoothing/cfg.dt, mode="constant")
    # Approximate the inverse of the motor lag using the planned command.
    command = desired + cfg.tau_motor*np.gradient(desired, cfg.dt)
    return target, command


def simulate(motion: Motion, cfg: Config, strategy: str, *,
             tau_model: float | None = None, drift: bool = False) -> Run:
    if strategy not in "ABCD" or len(strategy) != 1:
        raise ValueError(f"Unknown strategy {strategy!r}")
    target, base = feedforward(motion, cfg, strategy, tau_model)
    model_tau = cfg.tau_flow if tau_model is None else tau_model
    # D can retune only the derivative term using its resistance estimate.
    # The static slip compensation stays nominal; PI supplies the dosing trim.
    tau_sensitivity = (feedforward(motion, cfg, "C", model_tau + 1.)[1]-base
                       if strategy == "D" else np.zeros_like(base))
    resistance, change = resistance_profile(motion.t, motion.extrude, cfg, drift)
    noise = np.random.default_rng(cfg.seed).normal(0, cfg.sensor_noise, len(target))
    cmd, n, q, p, pm, estimated, r_est = (np.zeros_like(target) for _ in range(7))
    plant = Plant(cfg)
    old_cmd = 0.0
    amp_sat = slew_sat = 0
    # Apply the same sensor and observer filters to drag flow, pressure and
    # target (15 + 50 ms nominal low-frequency delay). Differentiating the
    # filtered pressure rather than raw readings reduces sensor noise.
    # By mass balance the filtered nozzle flow is V_rev*n - p/R_slip - C*dp/dt.
    f = -math.expm1(-cfg.dt/cfg.tau_observer)
    sensor_f = -math.expm1(-cfg.dt/cfg.tau_sensor)
    pf = sf = screw_sensor = ref_sensor = ref_filtered = 0.0
    r_hat = cfg.R
    numerator = 1.0/cfg.R
    denominator = 1.0
    integral = 0.0
    adapt = -math.expm1(-cfg.dt/cfg.tau_adapt)
    for i in range(len(target)):
        correction = 0.0
        advance_adjustment = 0.0
        active = strategy == "D" and motion.extrude[i]
        if strategy == "D":
            pf_old = pf
            pf += f*(plant.p_meas-pf)
            screw_sensor += sensor_f*(cfg.V_rev*plant.n-screw_sensor)
            sf += f*(screw_sensor-sf)
            balance = sf-pf/cfg.R_slip-cfg.C*(pf-pf_old)/cfg.dt
            # Exponentially weighted least squares of Q = p/R. Estimate
            # conductance from pressure and the filtered mass balance;
            # unlike pressure-only feedback, this identifies viscosity.
            if (pf > cfg.observer_min_pressure and balance > cfg.observer_min_flow
                    and motion.extrude[i]):
                numerator += adapt*(pf*balance-numerator)
                denominator += adapt*(pf*pf-denominator)
                r_hat = float(np.clip(denominator/numerator,
                                      cfg.observer_r_bounds[0]*cfg.R,
                                      cfg.observer_r_bounds[1]*cfg.R))
            q_hat = max(0., balance)
            estimated[i] = q_hat
            r_est[i] = r_hat
            if i:
                ref_sensor += sensor_f*(target[i-1]-ref_sensor)
                ref_filtered += f*(ref_sensor-ref_filtered)
            if active:
                # Match reference and observer delay, not raw pressure.
                error = ref_filtered-q_hat
                correction = cfg.slip_gain*(cfg.kp*error+integral)/cfg.V_rev
            else:
                integral = 0.0
            # The inverse's derivative coefficient is (1 + R/R_slip)*tau
            # = C*R. Normalize by the nominal slip gain because the
            # precomputed sensitivity already contains that gain.
            advance_adjustment = tau_sensitivity[i]*(cfg.C*r_hat/cfg.slip_gain-model_tau)
        request = base[i]+advance_adjustment+correction
        limited = max(-cfg.n_max, min(cfg.n_max, request))
        amp_sat += abs(request-limited) > 1e-9
        actual_cmd = old_cmd + max(-cfg.ndot_max*cfg.dt,
                                  min(cfg.ndot_max*cfg.dt, limited-old_cmd))
        slew_sat += abs(actual_cmd-limited) > 1e-9
        if active:
            # Conditional integration: freeze when the error would push
            # the actuator further into either amplitude or slew saturation.
            if abs(actual_cmd-request) < 1e-9 or error*(request-actual_cmd) < 0:
                integral += cfg.dt*cfg.ki*error
        old_cmd = actual_cmd
        plant.step(actual_cmd, resistance[i], noise[i])
        cmd[i], n[i], q[i], p[i], pm[i] = actual_cmd, plant.n, plant.q, plant.p, plant.p_meas
    return Run(strategy, target, cmd, n, q, p, pm, estimated, r_est, resistance,
               change, amp_sat, slew_sat)
