"""Illustrative parameters for large-scale paste printing, not a specific machine."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    dt: float = 0.001  # s
    nozzle: float = 10.0  # mm
    h: float = 6.0  # mm
    w_target: float = 12.0  # mm
    print_feed: float = 60.0  # mm/s
    travel_feed: float = 120.0  # mm/s
    a_max: float = 150.0  # mm/s²; tuned for a heavy paste-print head
    junction_deviation: float = 0.5  # mm
    V_rev: float = 2000.0  # mm³/rev
    tau_flow: float = 0.5  # s
    tau_motor: float = 0.03  # s
    n_max: float = 6.0  # rev/s, symmetric for retract
    ndot_max: float = 100.0  # rev/s²; tuned for a fast screw drive
    R: float = 0.0008  # bar s/mm³ (3.46 bar at nominal flow)
    R_slip: float = 0.0056  # bar s/mm³; seven times R, 12.5% nominal slip loss
    sensor_noise: float = 0.02  # bar, before sensor filtering
    tau_sensor: float = 0.015  # s
    tau_observer: float = 0.05  # s, matched pressure/screw filtering
    tau_adapt: float = 0.35  # s, resistance estimation memory
    observer_min_pressure: float = 0.7  # bar, reliable estimation gate
    observer_min_flow: float = 600.0  # mm³/s, reliable estimation gate
    observer_r_bounds: tuple[float, float] = (0.5, 2.0)  # relative to nominal R
    command_smoothing: float = 0.012  # s, symmetric advance smoothing
    drift_settle: float = 2.0  # s, reporting window after viscosity step
    kp: float = 1.5  # dimensionless: flow command / flow error
    ki: float = 0.8  # 1/s
    retract: bool = True
    retract_speed: float = 0.6  # rev/s
    retract_time: float = 0.12  # s
    stop_dwell: float = 0.35  # s, stationary after each print sequence
    final_dwell: float = 3.0  # s, measure residual ooze at end
    bin_size: float = 1.0  # mm
    drift_factor: float = 1.3
    drift_fraction: float = 0.4
    seed: int = 42

    @property
    def C(self) -> float:
        """Compliance in mm³/bar."""
        return self.tau_flow / self.parallel_resistance(self.R)

    def parallel_resistance(self, resistance: float) -> float:
        """Effective resistance of nozzle and slip paths in parallel."""
        return resistance*self.R_slip/(resistance+self.R_slip)

    @property
    def slip_gain(self) -> float:
        """Nominal drag flow required per unit of nozzle flow."""
        return 1 + self.R/self.R_slip

    @property
    def area(self) -> float:
        return self.h * self.w_target
