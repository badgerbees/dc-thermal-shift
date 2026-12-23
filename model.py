"""One-zone RC model, schedule accounting, and the hourly linear program."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linprog

from config import STEP_H, FloatArray, Scenario, Settings

TOL = 1e-7  # In each constraint's native units, with no relative tolerance.


class InfeasibleSchedule(RuntimeError):
    """No dispatch satisfies the selected constraints."""


def rc_coefficients(settings: Settings) -> tuple[float, float]:
    """Return ambient weight and thermal response for a constant-input hour."""
    resistance = settings.thermal_resistance_c_per_mw
    time_constant_h = settings.thermal_mass_mwh_per_c * resistance
    ambient_weight = float(-np.expm1(-STEP_H / time_constant_h))
    return ambient_weight, resistance * ambient_weight


@dataclass(frozen=True)
class Schedule:
    scenario: Scenario
    job_mw: FloatArray
    cooling_mw_th: FloatArray
    indoor_c: FloatArray  # Includes both endpoints.

    @property
    def batch_mw(self) -> FloatArray:
        return self.job_mw.sum(axis=0)

    @property
    def it_mw(self) -> FloatArray:
        return self.scenario.fixed_it_mw + self.batch_mw

    @property
    def parasitic_mw(self) -> FloatArray:
        return self.scenario.settings.parasitic_fraction * self.it_mw

    @property
    def cooling_mw(self) -> FloatArray:
        return self.cooling_mw_th / self.scenario.cop

    @property
    def grid_mw(self) -> FloatArray:
        return self.it_mw + self.parasitic_mw + self.cooling_mw

    @property
    def grid_mwh(self) -> float:
        return float(self.grid_mw.sum() * STEP_H)

    @property
    def peak_window_mwh(self) -> float:
        return float(self.grid_mw[self.scenario.peak_window].sum() * STEP_H)

    @property
    def peak_mw(self) -> float:
        return float(self.grid_mw.max())

    @property
    def energy_cost_usd(self) -> float:
        return float(self.scenario.price_usd_per_mwh @ self.grid_mw * STEP_H)

    @property
    def peak_cost_usd(self) -> float:
        return self.scenario.settings.peak_penalty_usd_per_mw * self.peak_mw

    @property
    def utility_cost_usd(self) -> float:
        return self.energy_cost_usd + self.peak_cost_usd

    @property
    def batch_ramp_mw(self) -> float:
        return float(np.abs(np.diff(self.batch_mw, prepend=0.0)).sum())

    @property
    def switching_cost_usd(self) -> float:
        return self.scenario.settings.switching_usd_per_mw * self.batch_ramp_mw

    @property
    def total_cost_usd(self) -> float:
        return self.utility_cost_usd + self.switching_cost_usd

    @property
    def hourly_pue(self) -> FloatArray:
        return self.grid_mw / self.it_mw

    @property
    def daily_pue(self) -> float:
        return self.grid_mwh / float(self.it_mw.sum() * STEP_H)


def validate(schedule: Schedule, *, thermal_cap: bool = True) -> None:
    """Check each physical constraint and per-job requirement in original units."""
    scenario = schedule.scenario
    s = scenario.settings
    hours = scenario.hours
    for values, shape in (
        (schedule.job_mw, (len(scenario.jobs), hours)),
        (schedule.cooling_mw_th, (hours,)),
        (schedule.indoor_c, (hours + 1,)),
    ):
        if values.shape != shape or not np.all(np.isfinite(values)):
            raise ValueError("Invalid schedule shape or non-finite values.")

    def check(label: str, residual: FloatArray) -> None:
        violation = np.max(residual, initial=0.0)
        if violation > TOL:
            raise ValueError(f"{label} violated by {violation:.6g}.")

    check("Nonnegative batch power", -schedule.job_mw)
    check("Batch pool or fleet capacity (MW)", schedule.batch_mw - scenario.batch_limit_mw)
    for job, power in zip(scenario.jobs, schedule.job_mw, strict=True):
        check(f"{job.name} arrival window (MW)", np.abs(power[:job.arrival]))
        check(f"{job.name} deadline window (MW)", np.abs(power[job.deadline:]))
        delivered_mwh = power[job.arrival:job.deadline].sum() * STEP_H
        check(f"{job.name} energy delivered by deadline (MWh)",
              np.array([abs(delivered_mwh - job.energy_mwh)]))

    cooling, indoor, grid = schedule.cooling_mw_th, schedule.indoor_c, schedule.grid_mw
    if not np.all(np.isfinite(grid)):
        raise ValueError("Non-finite grid draw.")
    check("Nonnegative cooling", -cooling)
    check("Chiller capacity (MW thermal)", cooling - s.cooling_cap_mw_th)
    if thermal_cap:
        check("Indoor temperature ceiling (°C)", indoor - s.max_indoor_c)
    check("Indoor temperature floor (°C)", s.min_indoor_c - indoor)
    check("Initial and terminal temperatures (°C)",
          np.abs(indoor[[0, -1]] - s.thermostat_c))
    weight, response = rc_coefficients(s)
    next_temp = indoor[:-1] + weight * (scenario.ambient_c - indoor[:-1])
    next_temp += response * (schedule.it_mw - cooling)
    check("RC thermal balance (°C)", np.abs(indoor[1:] - next_temp))
    check("Nonnegative grid draw", -grid)
    check("Substation capacity (MW)", grid - s.grid_cap_mw)
    check("Grid slew (MW per step)", np.abs(np.diff(grid)) - s.grid_slew_mw_per_h * STEP_H)


@dataclass(frozen=True)
class DispatchState:
    indoor_c: float
    previous_batch_mw: float = 0.0
    previous_grid_mw: float | None = None
    peak_mw: float = 0.0


@dataclass(frozen=True)
class Dispatch:
    job_mw: FloatArray
    cooling_mw_th: FloatArray
    indoor_c: FloatArray
    grid_mw: FloatArray
    temperature_shadow: FloatArray  # Positive cost relief, USD / °C.
    grid_shadow: FloatArray  # Positive cost relief, USD / MW.
    objective_usd: float


@dataclass(frozen=True)
class Optimization:
    schedule: Schedule
    temperature_shadow: FloatArray
    grid_shadow: FloatArray


def batch_matrices(
    scenario: Scenario, start: int, n: int,
) -> tuple[NDArray[np.intp], FloatArray, FloatArray, list[tuple[float, float | None]]]:
    """Job energy and batch-pool coefficients shared by the two planning LPs."""
    slots = np.arange(scenario.hours - start)
    count = len(scenario.jobs)
    batch = np.arange(count * slots.size).reshape(count, slots.size)
    batch_sum = np.zeros((slots.size, n))
    batch_sum[slots, batch] = 1.0
    job_energy = np.zeros((count, n))
    job_energy[np.arange(count)[:, None], batch] = STEP_H
    bounds = [(0.0, None if job.arrival <= start + hour < job.deadline else 0.0)
              for job in scenario.jobs for hour in slots]
    return batch, batch_sum, job_energy, bounds


def solve_dispatch(
    scenario: Scenario, start: int, forecast_c: FloatArray, remaining_mwh: FloatArray,
    state: DispatchState, *, thermal_cap: bool = True, hold_thermostat: bool = False,
) -> Dispatch:
    """Plan within the forecast window, with a batch-only feasibility tail if needed."""
    s = scenario.settings
    length = forecast_c.size
    hours = np.arange(length)
    stop = start + length
    first_extra = len(scenario.jobs) * (scenario.hours - start)
    cooling = first_extra + hours
    indoor = cooling[-1] + 1 + np.arange(length + 1)
    grid = indoor[-1] + 1 + hours
    switch = grid[-1] + 1 + hours
    peak = int(switch[-1]) + 1
    n = peak + 1

    batch, batch_sum, job_energy, bounds = batch_matrices(scenario, start, n)
    window_batch = batch_sum[:length]
    fixed = scenario.fixed_it_mw[start:stop]
    price = scenario.price_usd_per_mwh[start:stop] * STEP_H
    cop = scenario.cop_at_ambient(forecast_c)
    cost = np.zeros(n)
    cost[grid] = price
    cost[switch] = s.switching_usd_per_mw
    cost[peak] = s.peak_penalty_usd_per_mw

    weight, response = rc_coefficients(s)
    thermal = -response * window_batch
    thermal[hours, indoor[:-1]] = -(1 - weight)
    thermal[hours, indoor[1:]] = 1.0
    thermal[hours, cooling] = response
    grid_rows = np.zeros((length, n))
    grid_rows[hours, grid] = 1.0
    electrical = grid_rows - (1 + s.parasitic_fraction) * window_batch
    electrical[hours, cooling] = -1 / cop
    peak_rows = grid_rows.copy()
    peak_rows[:, peak] = -1.0

    grid_steps = np.diff(grid_rows, axis=0)
    grid_prior = np.zeros(length - 1)
    if state.previous_grid_mw is not None:
        grid_steps = np.diff(grid_rows, axis=0, prepend=0.0)
        grid_prior = np.r_[state.previous_grid_mw, grid_prior]
    grid_limit = s.grid_slew_mw_per_h * STEP_H
    batch_steps = np.diff(window_batch, axis=0, prepend=0.0)
    batch_prior = np.r_[state.previous_batch_mw, np.zeros(length - 1)]
    switch_rows = np.zeros((length, n))
    switch_rows[hours, switch] = -1.0

    interior = (s.min_indoor_c, s.max_indoor_c if thermal_cap else None)
    thermostat = (s.thermostat_c, s.thermostat_c)
    bounds += [(0.0, s.cooling_cap_mw_th)] * length
    bounds += [(state.indoor_c, state.indoor_c)]
    bounds += [thermostat if hold_thermostat else interior] * (length - 1) + [thermostat]
    bounds += [(0.0, s.grid_cap_mw)] * length + [(0.0, None)] * length
    bounds += [(state.peak_mw, None)]

    result = linprog(
        cost,
        A_eq=np.vstack((job_energy, thermal, electrical)),
        b_eq=np.concatenate((remaining_mwh, weight * forecast_c + response * fixed,
                             (1 + s.parasitic_fraction) * fixed)),
        A_ub=np.vstack((batch_sum, peak_rows, grid_steps, -grid_steps,
                        switch_rows + batch_steps, switch_rows - batch_steps)),
        b_ub=np.concatenate((scenario.batch_limit_mw[start:], np.zeros(length),
                             grid_limit + grid_prior, grid_limit - grid_prior, batch_prior, -batch_prior)),
        bounds=bounds,
        method="highs",
    )
    if result.status == 2:
        raise InfeasibleSchedule(f"Hour {start:02d}: {result.message}")
    if not result.success:
        raise RuntimeError(f"Schedule optimization failed at hour {start:02d}: {result.message}")

    job_mw, removal, indoor_c = result.x[batch], result.x[cooling], result.x[indoor]
    draw = result.x[grid]
    totals = job_mw.sum(axis=0)
    it = fixed + totals[:length]
    diff = np.abs(np.diff(totals[:length], prepend=state.previous_batch_mw))
    objective = (price @ draw + s.peak_penalty_usd_per_mw * max(state.peak_mw, draw.max())
                 + s.switching_usd_per_mw * diff.sum())
    job_slots = start + np.arange(scenario.hours - start)
    release = np.array([job.arrival for job in scenario.jobs])[:, None]
    deadline = np.array([job.deadline for job in scenario.jobs])[:, None]
    outside_window = (job_slots < release) | (job_slots >= deadline)
    error = max(
        np.max(np.abs(job_mw.sum(axis=1) * STEP_H - remaining_mwh), initial=0),
        np.max(np.abs(job_mw[outside_window]), initial=0), np.max(-job_mw, initial=0),
        np.max(totals - scenario.batch_limit_mw[start:]), np.max(-removal),
        np.max(removal - s.cooling_cap_mw_th), np.max(-draw), np.max(draw - s.grid_cap_mw),
        np.max(np.abs(draw - (1 + s.parasitic_fraction) * it - removal / cop)),
        np.max(np.abs(np.diff(indoor_c) - weight * (forecast_c - indoor_c[:-1]) - response * (it - removal))),
        np.max(np.abs(np.diff(draw, prepend=draw[0] if state.previous_grid_mw is None else state.previous_grid_mw)))
        - grid_limit, np.max(diff - result.x[switch]), draw.max() - result.x[peak],
        np.max(s.min_indoor_c - indoor_c), abs(indoor_c[0] - state.indoor_c),
        abs(indoor_c[-1] - s.thermostat_c), abs(float(result.fun) - objective),
    )
    if thermal_cap:
        error = max(error, float(np.max(indoor_c - s.max_indoor_c)))
    if hold_thermostat:
        error = max(error, float(np.max(np.abs(indoor_c[1:] - s.thermostat_c))))
    if not np.isfinite(error) or error > TOL:
        raise ValueError(f"Dispatch validation at hour {start:02d} failed, residual {error:.3g}.")
    temperature_shadow = -result.upper.marginals[indoor]
    temperature_shadow[[0, -1]] = 0.0  # Fixed endpoints are not ceiling constraints.
    return Dispatch(job_mw[:, :length], removal, indoor_c, draw, temperature_shadow,
                    -result.upper.marginals[grid], float(objective))


def solve_oracle(
    scenario: Scenario, *, thermal_cap: bool = True, hold_thermostat: bool = False,
) -> Optimization:
    planned = solve_dispatch(scenario, 0, scenario.ambient_c, np.array([j.energy_mwh for j in scenario.jobs]),
                             DispatchState(scenario.settings.thermostat_c), thermal_cap=thermal_cap,
                             hold_thermostat=hold_thermostat)
    schedule = Schedule(scenario, planned.job_mw, planned.cooling_mw_th, planned.indoor_c)
    validate(schedule, thermal_cap=thermal_cap)
    if abs(schedule.total_cost_usd - planned.objective_usd) > TOL:
        raise ValueError("Solver and schedule objectives disagree.")
    return Optimization(schedule, planned.temperature_shadow, planned.grid_shadow)


def optimize(scenario: Scenario) -> Schedule:
    return solve_oracle(scenario).schedule
