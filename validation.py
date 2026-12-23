"""Reproducible lower bound, controlled limits, finite differences, and toy case."""

from dataclasses import dataclass, replace

import numpy as np

from baseline import run_fcfs
from config import STEP_H, Job, Scenario, Settings
from model import TOL, Optimization, Schedule, optimize, solve_oracle
from sensitivity import savings, with_batch_share


@dataclass(frozen=True)
class Validation:
    relaxed: Schedule
    gap_pct: float
    flat_unrestricted_pct: float
    flat_variable_cop_usd: float
    flat_constant_cop_usd: float
    zero_batch_fcfs_usd: float
    zero_batch_control_usd: float
    zero_batch_unrestricted_usd: float
    temperature_shadow_fd: float
    tight_grid_cap_mw: float
    tight_grid_shadow: float
    tight_grid_shadow_fd: float
    toy: Schedule


def _close(actual: float, expected: float, label: str, tolerance: float = TOL) -> None:
    if not np.isfinite(actual) or abs(actual - expected) > tolerance:
        raise ValueError(f"{label}: expected {expected:.9g}, got {actual:.9g}.")


def _toy_example() -> Schedule:
    settings = Settings(
        fleet_peak_mw=4.0, idle_fraction=0.25, supply_c=20.0, outdoor_cop_loss_per_c=0.0,
        parasitic_fraction=0.0, batch_cap_mw=1.0, peak_start=1, peak_end=2,
        peak_penalty_usd_per_mw=0.0, switching_usd_per_mw=0.0,
    )
    # Normalize the published curve's COP at 20°C (3.194) to exactly 3 for hand arithmetic.
    toy = Scenario(np.full(3, settings.thermostat_c), np.zeros(3),
                   (Job("A", 0, 2, 1.0), Job("B", 1, 3, 1.0)),
                   np.array([30.0, 60.0, 30.0]), settings, 1 - 3 / 3.194)
    result = solve_oracle(toy, hold_thermostat=True).schedule
    np.testing.assert_allclose(result.job_mw, [[1, 0, 0], [0, 0, 1]], atol=TOL, rtol=0)
    np.testing.assert_allclose(result.cooling_mw_th, [2, 1, 2], atol=TOL, rtol=0)
    np.testing.assert_allclose(result.grid_mw, [8/3, 4/3, 8/3], atol=TOL, rtol=0)
    _close(result.batch_mw.sum() * STEP_H, 2.0, "Toy batch energy")
    _close(result.grid_mwh, 20/3, "Toy grid energy")
    _close(result.total_cost_usd, 240.0, "Toy energy cost")
    return result


def run_validation(nominal: Scenario, solution: Optimization) -> Validation:
    s = nominal.settings
    oracle = solution.schedule
    relaxed = solve_oracle(nominal, thermal_cap=False).schedule
    gap = oracle.total_cost_usd - relaxed.total_cost_usd
    if gap < -TOL:
        raise ValueError("Removing the indoor ceiling increased the optimum.")

    flat = replace(nominal, price_usd_per_mwh=np.full(nominal.hours, nominal.price_usd_per_mwh.mean()))
    flat_unrestricted = savings(run_fcfs(flat), optimize(flat)).cost_pct
    controlled = replace(flat, settings=replace(flat.settings, peak_penalty_usd_per_mw=0.0,
                                                switching_usd_per_mw=0.0))
    variable = solve_oracle(controlled, hold_thermostat=True).schedule
    variable_savings = run_fcfs(controlled).energy_cost_usd - variable.energy_cost_usd
    if variable_savings <= TOL:
        raise ValueError("The flat-tariff COP-only check did not show the expected savings.")
    constant = replace(controlled, settings=replace(controlled.settings, outdoor_cop_loss_per_c=0.0))
    constant_plan = solve_oracle(constant, hold_thermostat=True).schedule
    constant_savings = run_fcfs(constant).energy_cost_usd - constant_plan.energy_cost_usd
    _close(constant_savings, 0.0, "Flat tariff and constant COP")

    zero = with_batch_share(nominal, 0.0)
    zero_fcfs = run_fcfs(zero)
    zero_control = solve_oracle(zero, hold_thermostat=True).schedule
    zero_unrestricted = optimize(zero)
    _close(zero_control.total_cost_usd, zero_fcfs.total_cost_usd, "Zero batch with the shared thermostat")

    # An unrestricted optimizer also equals FCFS when ambient, IT and tariff are constant.
    equilibrium = replace(zero, ambient_c=np.full(zero.hours, s.thermostat_c),
                          fixed_utilization=np.full(zero.hours, zero.fixed_utilization.mean()),
                          price_usd_per_mwh=flat.price_usd_per_mwh)
    _close(optimize(equilibrium).total_cost_usd, run_fcfs(equilibrium).total_cost_usd,
           "Zero batch at thermal equilibrium")

    delta = 1e-4
    warmer_cap = replace(nominal, settings=replace(s, max_indoor_c=s.max_indoor_c + delta))
    thermal_fd = (oracle.total_cost_usd - optimize(warmer_cap).total_cost_usd) / delta
    _close(thermal_fd, float(solution.temperature_shadow.sum()), "Thermal dual finite difference", 1e-4)

    tight_cap = oracle.peak_mw - 0.2
    tight = replace(nominal, settings=replace(s, grid_cap_mw=tight_cap))
    tight_solution = solve_oracle(tight)
    cap_relaxed = replace(tight, settings=replace(tight.settings, grid_cap_mw=tight_cap + delta))
    grid_fd = (tight_solution.schedule.total_cost_usd - optimize(cap_relaxed).total_cost_usd) / delta
    grid_shadow = float(tight_solution.grid_shadow.sum())
    if grid_shadow <= TOL:
        raise ValueError("The tightened grid-cap case did not bind economically.")
    _close(grid_fd, grid_shadow, "Grid dual finite difference", 1e-4)

    return Validation(relaxed, 100 * gap / oracle.total_cost_usd, flat_unrestricted, variable_savings,
                      constant_savings, zero_fcfs.total_cost_usd, zero_control.total_cost_usd,
                      zero_unrestricted.total_cost_usd, thermal_fd, tight_cap, grid_shadow, grid_fd,
                      _toy_example())
