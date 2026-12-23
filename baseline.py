"""Three workload policies replayed with the same physical thermostat."""

import numpy as np
from scipy.optimize import linprog

from config import STEP_H, FloatArray, Scenario
from model import InfeasibleSchedule, Schedule, batch_matrices, validate


def thermostat_schedule(scenario: Scenario, job_mw: FloatArray) -> Schedule:
    s = scenario.settings
    indoor = np.full(scenario.hours + 1, s.thermostat_c)
    it_mw = scenario.fixed_it_mw + job_mw.sum(axis=0)
    cooling = it_mw + (scenario.ambient_c - indoor[:-1]) / s.thermal_resistance_c_per_mw
    schedule = Schedule(scenario, job_mw, cooling, indoor)
    validate(schedule)
    return schedule


def run_fcfs(scenario: Scenario) -> Schedule:
    remaining = np.array([job.energy_mwh for job in scenario.jobs])
    job_mw = np.zeros((len(scenario.jobs), scenario.hours))
    # Python's stable sort breaks ties in input order.
    queue_order = sorted(range(len(scenario.jobs)), key=lambda i: scenario.jobs[i].arrival)
    for hour, batch_limit in enumerate(scenario.batch_limit_mw):
        capacity_mwh = batch_limit * STEP_H
        for i in queue_order:
            if scenario.jobs[i].arrival > hour or capacity_mwh <= 0:
                break
            delivered = min(capacity_mwh, remaining[i])
            job_mw[i, hour] = delivered / STEP_H
            remaining[i] -= delivered
            capacity_mwh -= delivered

    return thermostat_schedule(scenario, job_mw)


def run_flat(scenario: Scenario) -> Schedule:
    job_mw = np.zeros((len(scenario.jobs), scenario.hours))
    for power, job in zip(job_mw, scenario.jobs, strict=True):
        power[job.arrival:job.deadline] = job.energy_mwh / ((job.deadline - job.arrival) * STEP_H)
    return thermostat_schedule(scenario, job_mw)


def run_static_cooling(scenario: Scenario) -> Schedule:
    """Optimize only energy charges under a 30%-of-IT cooling proxy, then replay."""
    if not scenario.jobs:
        return thermostat_schedule(scenario, np.zeros((0, scenario.hours)))
    s = scenario.settings
    n = len(scenario.jobs) * scenario.hours
    batch, batch_sum, job_energy, bounds = batch_matrices(scenario, 0, n)
    grid_factor = 1 + s.parasitic_fraction + s.static_cooling_fraction
    draw_rows = grid_factor * batch_sum
    fixed_draw = grid_factor * scenario.fixed_it_mw
    grid_steps = np.diff(draw_rows, axis=0)
    fixed_steps = np.diff(fixed_draw)
    slew = s.grid_slew_mw_per_h * STEP_H
    result = linprog(
        scenario.price_usd_per_mwh @ draw_rows * STEP_H,
        A_eq=job_energy, b_eq=np.array([job.energy_mwh for job in scenario.jobs]),
        A_ub=np.vstack((batch_sum, draw_rows, grid_steps, -grid_steps)),
        b_ub=np.concatenate((scenario.batch_limit_mw, s.grid_cap_mw - fixed_draw,
                             slew - fixed_steps, slew + fixed_steps)),
        bounds=bounds, method="highs",
    )
    if result.status == 2:
        raise InfeasibleSchedule(f"StaticCoolingLP proxy: {result.message}")
    if not result.success:
        raise RuntimeError(f"StaticCoolingLP failed: {result.message}")
    return thermostat_schedule(scenario, result.x[batch])
