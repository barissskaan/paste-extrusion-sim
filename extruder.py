"""Screw drag, pressure-driven backflow and compressible paste (bar, mm³, s)."""
from dataclasses import dataclass
import math
import numpy as np
from config import Config


@dataclass
class Plant:
    cfg: Config
    n: float = 0.0
    p: float = 0.0
    p_meas: float = 0.0
    q: float = 0.0

    @property
    def q_screw(self) -> float:
        """Net screw delivery after pressure-driven backflow [mm³/s]."""
        return self.cfg.V_rev*self.n - self.p/self.cfg.R_slip

    def step(self, n_cmd: float, resistance: float, noise: float = 0.0) -> None:
        c = self.cfg
        target = max(-c.n_max, min(c.n_max, n_cmd))
        delta = (target-self.n) * (-math.expm1(-c.dt/c.tau_motor))
        self.n += max(-c.ndot_max*c.dt, min(c.ndot_max*c.dt, delta))
        # Integrate pressure, not flow: p is continuous across a resistance
        # step, while Q=p/R jumps. With constant drag flow over this tick:
        # C dp/dt = V_rev*n - p/R_slip - p/R.
        # Nozzle and slip are parallel resistances; clamp at ambient pressure.
        effective_R = c.parallel_resistance(resistance)
        alpha = -math.expm1(-c.dt/(effective_R*c.C))
        self.p = max(0.0, self.p + alpha*(effective_R*c.V_rev*self.n - self.p))
        self.q = self.p / resistance
        self.p_meas += (-math.expm1(-c.dt/c.tau_sensor)) * (self.p+noise-self.p_meas)


def resistance_profile(t: np.ndarray, extrude: np.ndarray, cfg: Config,
                       drift: bool) -> tuple[np.ndarray, int | None]:
    indices = np.flatnonzero(extrude)
    change = int(indices[int(cfg.drift_fraction*(len(indices)-1))]) if drift else None
    values = np.full(len(t), cfg.R)
    if change is not None:
        values[change:] *= cfg.drift_factor
    return values, change
