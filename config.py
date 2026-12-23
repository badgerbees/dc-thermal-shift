"""ERCOT North scenario inputs in CDT, MW, MWh, and US dollars."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
HOURS = 24
STEP_H = 1.0
SEED = 20261222
MONTE_CARLO_RUNS = 500
HEATWAVE_SHIFTS_C = (0.0, 1.0, 2.0, 3.0)
AMBIENT_SHIFT_LIMIT_C = 1.5
DIURNAL_JITTER_LIMIT_C = 0.6
COP_DEGRADATION_LIMIT = 0.15
BATCH_SHARE_JITTER = 0.035
MPC_WINDOW = 4
MPC_TRIALS = 16
MPC_NOISE_C = (0.0, 0.25, 0.5, 0.75, 1.0)


@dataclass(frozen=True)
class Settings:
    # Effective building and equipment thermal mass and envelope resistance.
    thermal_mass_mwh_per_c: float = 1.8
    thermal_resistance_c_per_mw: float = 9.0
    min_indoor_c: float = 22.0  # Assumed operating floor.
    max_indoor_c: float = 27.0  # ASHRAE recommended upper inlet limit for A1–A4.
    thermostat_c: float = 27.0  # Shared initial/terminal state and baseline thermostat.

    supply_c: float = 21.0  # Exogenous CRAC supply air. Indoor rack inlet is a separate state.
    outdoor_cop_loss_per_c: float = 0.025  # Assumed heat-rejection correction relative to 30°C.
    outdoor_cop_factor_floor: float = 0.55
    outdoor_cop_factor_ceiling: float = 1.15
    fleet_peak_mw: float = 6.9
    idle_fraction: float = 0.28  # Always-on fleet power at zero utilization / peak IT power.
    cooling_cap_mw_th: float = 8.5
    parasitic_fraction: float = 0.08  # Separate electrical overhead outside the IT zone.
    batch_cap_mw: float = 3.0
    grid_cap_mw: float = 10.5
    grid_slew_mw_per_h: float = 5.0  # Change between successive in-day draws.
    static_cooling_fraction: float = 0.30

    # Reporting/sweep window for the hourly ERCOT North price profile, end exclusive.
    peak_start: int = 14
    peak_end: int = 19
    peak_penalty_usd_per_mw: float = 300.0  # Assumed one-day demand cost, $/MW-day.
    switching_usd_per_mw: float = 5.0  # Assumed $ per MW of absolute batch change.

    @property
    def idle_mw(self) -> float:
        return self.fleet_peak_mw * self.idle_fraction

    @property
    def dynamic_capacity_mw(self) -> float:
        return self.fleet_peak_mw * (1 - self.idle_fraction)


@dataclass(frozen=True)
class Job:
    name: str
    arrival: int
    deadline: int  # Exclusive slot bound. 24 permits execution in 23:00–24:00.
    energy_mwh: float


@dataclass(frozen=True)
class Scenario:
    ambient_c: FloatArray
    fixed_utilization: FloatArray  # Fraction of fleet capacity used by nondeferrable work.
    jobs: tuple[Job, ...]
    price_usd_per_mwh: FloatArray  # Day-ahead load-zone settlement price by hour.
    settings: Settings = Settings()
    cop_degradation: float = 0.0

    def __post_init__(self) -> None:
        if self.ambient_c.ndim != 1 or self.ambient_c.size == 0:
            raise ValueError("Expected a nonempty one-dimensional ambient profile.")
        for profile in (self.ambient_c, self.fixed_utilization, self.price_usd_per_mwh):
            if profile.shape != (self.hours,) or not np.all(np.isfinite(profile)):
                raise ValueError("Expected finite hourly profiles of equal length.")
        if np.any((self.fixed_utilization < 0) | (self.fixed_utilization > 1)):
            raise ValueError("Fixed utilization must be in [0, 1].")
        if not 0 <= self.cop_degradation < 1:
            raise ValueError("COP degradation must be in [0, 1).")
        for job in self.jobs:
            if not 0 <= job.arrival < job.deadline <= self.hours:
                raise ValueError(f"Invalid arrival/deadline window for {job.name}.")
            if not np.isfinite(job.energy_mwh) or job.energy_mwh < 0:
                raise ValueError(f"Invalid energy for {job.name}.")

    @property
    def hours(self) -> int:
        return self.ambient_c.size

    @property
    def fixed_it_mw(self) -> FloatArray:
        s = self.settings
        return s.idle_mw + s.dynamic_capacity_mw * self.fixed_utilization

    @property
    def batch_limit_mw(self) -> FloatArray:
        s = self.settings
        return np.minimum(s.batch_cap_mw, s.dynamic_capacity_mw * (1 - self.fixed_utilization))

    @property
    def peak_window(self) -> NDArray[np.bool_]:
        hours = np.arange(self.hours)
        return (hours >= self.settings.peak_start) & (hours < self.settings.peak_end)

    @property
    def peak_price_ratio(self) -> float:
        peak = self.peak_window
        return float(self.price_usd_per_mwh[peak].mean() / self.price_usd_per_mwh[~peak].mean())

    @property
    def cop(self) -> FloatArray:
        return self.cop_at_ambient(self.ambient_c)

    def cop_at_ambient(self, ambient_c: FloatArray) -> FloatArray:
        s = self.settings
        supply = s.supply_c
        supply_cop = 0.0068 * supply**2 + 0.0008 * supply + 0.458
        outdoor_factor = np.clip(1 - s.outdoor_cop_loss_per_c * (ambient_c - 30),
                                 s.outdoor_cop_factor_floor, s.outdoor_cop_factor_ceiling)
        return supply_cop * outdoor_factor * (1 - self.cop_degradation)


def nominal_scenario() -> Scenario:
    # Synthetic DFW summer peak day, informed by NOAA DFW station normals.
    ambient = np.array([
        28.0, 27.0, 26.0, 25.0, 24.5, 24.0, 24.2, 25.0,
        26.7, 28.9, 31.0, 33.0, 34.9, 36.4, 37.6, 38.0,
        37.7, 37.0, 35.8, 34.2, 32.5, 31.4, 30.2, 29.1,
    ])
    # Representative ERCOT LZ_NORTH DAM settlement prices. The July 22, 2026
    # demand record and the reported summer-wide $229/MWh high are context,
    # not a claim about an observed LZ_NORTH price on that day.
    prices = np.array([
        28.0, 25.0, 23.0, 21.0, 19.0, 18.0, 24.0, 32.0,
        37.0, 41.0, 47.0, 55.0, 68.0, 89.0, 110.0, 132.0,
        164.0, 195.0, 229.0, 98.0, 64.0, 48.0, 36.0, 31.0,
    ])
    fixed_it = np.array([
        2.95, 2.92, 2.89, 2.88, 2.88, 2.91, 2.97, 3.04,
        3.12, 3.19, 3.22, 3.24, 3.27, 3.29, 3.31, 3.33,
        3.35, 3.36, 3.34, 3.30, 3.22, 3.14, 3.06, 3.00,
    ])
    jobs = (
        Job("Early ingest", 0, 8, 2.8),
        Job("Backup", 4, 12, 2.1),
        Job("Index refresh", 9, 17, 3.0),
        Job("Analytics", 13, 23, 4.4),
        Job("Model training", 16, 24, 5.0),
        Job("Media encoding", 18, 24, 3.8),
        Job("Late ingest", 20, 24, 1.5),
    )
    settings = Settings()
    fixed_utilization = (fixed_it - settings.idle_mw) / settings.dynamic_capacity_mw
    return Scenario(ambient, fixed_utilization, jobs, prices, settings)
