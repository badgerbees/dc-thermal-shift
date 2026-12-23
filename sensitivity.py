"""Paired comparisons under heatwaves and seeded input uncertainty."""

from dataclasses import dataclass, replace

import numpy as np

from baseline import run_fcfs
from config import (
    AMBIENT_SHIFT_LIMIT_C, BATCH_SHARE_JITTER, COP_DEGRADATION_LIMIT, DIURNAL_JITTER_LIMIT_C,
    HEATWAVE_SHIFTS_C, MONTE_CARLO_RUNS, MPC_NOISE_C, MPC_TRIALS, MPC_WINDOW, SEED, STEP_H,
    FloatArray, Scenario,
)
from model import (
    TOL, DispatchState, InfeasibleSchedule, Schedule, optimize, rc_coefficients, solve_dispatch,
    solve_oracle, validate,
)


@dataclass(frozen=True)
class Savings:
    cost_pct: float  # Combined ToU cost, peak penalty, and switching cost.
    peak_mw: float


@dataclass(frozen=True)
class MonteCarlo:
    ambient_shift_c: FloatArray
    cop_degradation: FloatArray
    batch_share: FloatArray
    cost_pct: FloatArray
    peak_mw: FloatArray


def savings(fcfs: Schedule, optimized: Schedule) -> Savings:
    return Savings(
        100 * (fcfs.total_cost_usd - optimized.total_cost_usd) / fcfs.total_cost_usd,
        fcfs.peak_mw - optimized.peak_mw,
    )


def heatwave_sweep(nominal: Scenario) -> dict[float, Savings]:
    results = {}
    for shift in HEATWAVE_SHIFTS_C:
        case = replace(nominal, ambient_c=nominal.ambient_c + shift)
        results[shift] = savings(run_fcfs(case), optimize(case))
    return results


def with_batch_share(nominal: Scenario, share: float) -> Scenario:
    """Reallocate utilization-dependent demand while preserving total daily IT energy."""
    s = nominal.settings
    fixed_dynamic_mwh = (nominal.fixed_it_mw - s.idle_mw).sum() * STEP_H
    batch_mwh = sum(job.energy_mwh for job in nominal.jobs)
    it_mwh = nominal.fixed_it_mw.sum() * STEP_H + batch_mwh
    target_dynamic = (1 - share) * it_mwh - nominal.hours * STEP_H * s.idle_mw
    if not 0 <= share <= 1 or target_dynamic < 0 or fixed_dynamic_mwh <= 0 or batch_mwh <= 0:
        raise ValueError(f"Batch share {share:.1%} conflicts with the fleet idle floor or demand profile.")
    return replace(nominal, fixed_utilization=nominal.fixed_utilization * target_dynamic / fixed_dynamic_mwh,
                   jobs=tuple(replace(job, energy_mwh=job.energy_mwh * share * it_mwh / batch_mwh)
                              for job in nominal.jobs))


def run_monte_carlo(
    nominal: Scenario, runs: int = MONTE_CARLO_RUNS, seed: int = SEED,
) -> MonteCarlo:
    if runs < 1:
        raise ValueError("Monte Carlo requires at least one run.")
    rng = np.random.default_rng(seed)
    shift = rng.uniform(-AMBIENT_SHIFT_LIMIT_C, AMBIENT_SHIFT_LIMIT_C, runs)
    amplitude = rng.uniform(0.0, DIURNAL_JITTER_LIMIT_C, runs)
    phase = rng.uniform(0.0, 2 * np.pi, runs)
    cop_loss = rng.uniform(0.0, COP_DEGRADATION_LIMIT, runs)

    fixed_mwh = nominal.fixed_it_mw.sum() * STEP_H
    batch_mwh = sum(job.energy_mwh for job in nominal.jobs)
    if batch_mwh <= 0:
        raise ValueError("Monte Carlo requires a positive nominal batch energy.")
    total_it_mwh = fixed_mwh + batch_mwh
    nominal_share = batch_mwh / total_it_mwh
    share = rng.uniform(max(0.0, nominal_share - BATCH_SHARE_JITTER),
                        min(1.0, nominal_share + BATCH_SHARE_JITTER), runs)
    cost_pct, peak_mw = np.empty(runs), np.empty(runs)
    diurnal_phase = 2 * np.pi * np.arange(nominal.hours) / nominal.hours
    for i in range(runs):
        case = replace(
            with_batch_share(nominal, float(share[i])),
            ambient_c=nominal.ambient_c + shift[i] + amplitude[i] * np.cos(diurnal_phase + phase[i]),
            cop_degradation=float(cop_loss[i]),
        )
        try:
            result = savings(run_fcfs(case), optimize(case))
        except (RuntimeError, ValueError) as exc:
            raise RuntimeError(f"Monte Carlo trial {i + 1}/{runs} failed: {exc}") from exc
        cost_pct[i], peak_mw[i] = result.cost_pct, result.peak_mw

    return MonteCarlo(shift, cop_loss, share, cost_pct, peak_mw)


def quartiles(values: FloatArray) -> tuple[float, float, float]:
    q1, median, q3 = np.percentile(values, [25, 50, 75])
    return float(q1), float(median), float(q3)


@dataclass(frozen=True)
class Sweeps:
    flex_share: FloatArray
    flex_savings_pct: FloatArray
    price_ratio: FloatArray
    price_savings_pct: FloatArray
    fixed_plan_savings_pct: FloatArray
    fixed_plan_breakeven: float | None
    thermal_mass: FloatArray
    precooling_c: FloatArray
    stored_heat_mwh_th: FloatArray
    switching_weights: FloatArray
    utility_cost_usd: FloatArray
    batch_ramp_mw: FloatArray


def rubric_sweeps(nominal: Scenario, fcfs: Schedule, oracle: Schedule) -> Sweeps:
    flex_share = np.linspace(0, 0.5, 11)
    flex_savings = []
    for share in flex_share:
        case = with_batch_share(nominal, float(share))
        flex_savings.append(savings(run_fcfs(case), optimize(case)).cost_pct)

    s = nominal.settings
    peak = nominal.peak_window
    nominal_ratio = nominal.peak_price_ratio
    price_ratio = np.unique(np.r_[0.10, 0.15, np.arange(0.25, 7.01, 0.25), nominal_ratio])
    price_savings, fixed_plan_savings = [], []
    for ratio in price_ratio:
        prices = nominal.price_usd_per_mwh * np.where(peak, ratio / nominal_ratio, 1.0)
        case = replace(nominal, price_usd_per_mwh=prices)
        fixed_fcfs = replace(fcfs, scenario=case)
        price_savings.append(savings(fixed_fcfs, optimize(case)).cost_pct)
        fixed_plan_savings.append(savings(fixed_fcfs, replace(oracle, scenario=case)).cost_pct)

    draw_difference_mwh = (fcfs.grid_mw - oracle.grid_mw) * STEP_H
    intercept = (nominal.price_usd_per_mwh[~peak] @ draw_difference_mwh[~peak]
                 + fcfs.peak_cost_usd - oracle.peak_cost_usd
                 + fcfs.switching_cost_usd - oracle.switching_cost_usd)
    slope = nominal.price_usd_per_mwh[peak] @ draw_difference_mwh[peak] / nominal_ratio
    breakeven = float(-intercept / slope) if abs(slope) > TOL else None

    thermal_mass = np.array([0.3, 0.6, 1.0, 1.4, s.thermal_mass_mwh_per_c, 2.4, 3.2, 4.0])
    precooling = []
    for mass in thermal_mass:
        case = replace(nominal, settings=replace(s, thermal_mass_mwh_per_c=float(mass)))
        plan = optimize(case)
        precooling.append(s.thermostat_c - plan.indoor_c[s.peak_start])

    switching = np.unique(np.r_[0.0, 1.5, 3.0, s.switching_usd_per_mw, 10.0, 20.0, 40.0, 80.0, 160.0])
    utility, ramp = [], []
    for weight in switching:
        case = replace(nominal, settings=replace(s, switching_usd_per_mw=float(weight)))
        plan = optimize(case)
        utility.append(plan.utility_cost_usd)
        ramp.append(plan.batch_ramp_mw)
    if np.any(np.diff(ramp) > TOL) or np.any(np.diff(utility) < -TOL):
        raise ValueError("Switching sweep violates the weighted-sum tradeoff.")

    return Sweeps(flex_share, np.array(flex_savings), price_ratio, np.array(price_savings),
                  np.array(fixed_plan_savings), breakeven, thermal_mass, np.array(precooling),
                  thermal_mass * precooling, switching, np.array(utility), np.array(ramp))


@dataclass(frozen=True)
class ThermalPhase:
    first_binding_hour: int | None
    feasible_shift_c: float
    infeasible_shift_c: float
    relaxed_peak_c: float | None


def thermal_phase(nominal: Scenario, oracle: Schedule) -> ThermalPhase:
    """Find the hot-side feasibility boundary while holding the workload fixed."""
    cap = nominal.settings.max_indoor_c
    binding = np.flatnonzero(oracle.indoor_c[1:-1] >= cap - TOL) + 1

    def feasible(shift: float) -> bool:
        case = replace(nominal, ambient_c=nominal.ambient_c + shift)
        try:
            optimize(case)
        except InfeasibleSchedule:
            return False
        return True

    lo = 0.0
    for hi in np.arange(1.0, 101.0):
        if not feasible(float(hi)):
            break
        lo = float(hi)
    else:
        raise ValueError("Thermal feasibility boundary exceeds the stress-test range.")
    while hi - lo > 0.005:
        middle = (lo + hi) / 2
        if feasible(middle):
            lo = middle
        else:
            hi = middle
    case = replace(nominal, ambient_c=nominal.ambient_c + hi)
    try:
        relaxed = solve_oracle(case, thermal_cap=False).schedule
        relaxed_peak = float(relaxed.indoor_c.max())
    except InfeasibleSchedule:
        relaxed_peak = None
    return ThermalPhase(int(binding[0]) if binding.size else None, float(lo), float(hi), relaxed_peak)


def run_rolling_mpc(scenario: Scenario, noise_c: FloatArray) -> Schedule:
    """Evaluate the synthetic forecast-error experiment against a realized trace."""
    if (noise_c.shape != (scenario.hours, MPC_WINDOW) or not np.all(np.isfinite(noise_c))
            or np.any(noise_c[:, 0] != 0)):
        raise ValueError("MPC noise must have one finite row per hour and zero error at lead 0.")
    future = np.minimum(np.arange(scenario.hours)[:, None] + np.arange(MPC_WINDOW), scenario.hours - 1)
    return run_forecast_mpc(scenario, scenario.ambient_c[future] + noise_c)


def run_forecast_mpc(
    scenario: Scenario, ambient_forecast_c: FloatArray, *, hold_thermostat: bool = False,
) -> Schedule:
    """Commit one hour, then replan from its realized state and remaining job energy."""
    if (ambient_forecast_c.ndim != 2 or ambient_forecast_c.shape[0] != scenario.hours
            or ambient_forecast_c.shape[1] == 0 or not np.all(np.isfinite(ambient_forecast_c))
            or not np.array_equal(ambient_forecast_c[:, 0], scenario.ambient_c)):
        raise ValueError("MPC needs one finite forecast row per hour beginning with the measured ambient.")
    s = scenario.settings
    jobs = np.zeros((len(scenario.jobs), scenario.hours))
    target = np.array([job.energy_mwh for job in scenario.jobs])
    cooling = np.zeros(scenario.hours)
    indoor = np.full(scenario.hours + 1, s.thermostat_c)
    state = DispatchState(s.thermostat_c)
    weight, response = rc_coefficients(s)
    for hour in range(scenario.hours):
        horizon = min(ambient_forecast_c.shape[1], scenario.hours - hour)
        forecast = ambient_forecast_c[hour, :horizon]
        remaining = target - jobs[:, :hour].sum(axis=1) * STEP_H
        remaining[np.abs(remaining) <= TOL / 10] = 0.0
        decision = solve_dispatch(scenario, hour, forecast, remaining, state, hold_thermostat=hold_thermostat)
        jobs[:, hour] = decision.job_mw[:, 0]
        cooling[hour] = decision.cooling_mw_th[0]
        batch_mw = float(jobs[:, hour].sum())
        it = scenario.fixed_it_mw[hour] + batch_mw
        indoor[hour + 1] = (indoor[hour] + weight * (scenario.ambient_c[hour] - indoor[hour])
                            + response * (it - cooling[hour]))
        grid = (1 + s.parasitic_fraction) * it + cooling[hour] / scenario.cop[hour]
        state = DispatchState(float(indoor[hour + 1]), batch_mw, float(grid), max(state.peak_mw, float(grid)))
    schedule = Schedule(scenario, jobs, cooling, indoor)
    validate(schedule)
    return schedule


@dataclass(frozen=True)
class MPCComparison:
    eta_c: FloatArray
    oracle_usd: float
    cost_usd: FloatArray  # Noise levels × replicates.


def mpc_comparison(scenario: Scenario, oracle: Schedule) -> MPCComparison:
    eta_c = np.array(MPC_NOISE_C)
    rng = np.random.default_rng(SEED + 1)
    # Common random numbers across noise levels. The measured hour has k = 0.
    draws = rng.uniform(-1.0, 1.0, (MPC_TRIALS, scenario.hours, MPC_WINDOW)) * np.arange(MPC_WINDOW)
    costs = np.empty((eta_c.size, MPC_TRIALS))
    for i, eta in enumerate(eta_c):
        for j, draw in enumerate(draws):
            if eta == 0 and j > 0:
                costs[i, j] = costs[i, 0]
                continue
            try:
                schedule = run_rolling_mpc(scenario, eta * draw)
            except InfeasibleSchedule as exc:
                raise InfeasibleSchedule(f"MPC trial {j + 1}, eta {eta:g}: {exc}") from exc
            costs[i, j] = schedule.total_cost_usd
    if np.any(costs < oracle.total_cost_usd - TOL):
        raise ValueError("A realized MPC schedule is cheaper than the full-horizon optimum.")
    return MPCComparison(eta_c, oracle.total_cost_usd, costs)
