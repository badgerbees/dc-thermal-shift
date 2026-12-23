"""Run the four-policy comparison, validation, sensitivity studies, and figures."""

from pathlib import Path

import numpy as np

from baseline import run_fcfs, run_flat, run_static_cooling
from config import MPC_WINDOW, SEED, STEP_H, nominal_scenario
from model import TOL, Optimization, Schedule, solve_oracle
from plots import save_plots
from sensitivity import (
    MPCComparison, Sweeps, ThermalPhase, heatwave_sweep, mpc_comparison, quartiles, rubric_sweeps,
    run_monte_carlo, savings, thermal_phase,
)
from validation import Validation, run_validation


def print_comparison(schedules: dict[str, Schedule]) -> None:
    rows = (
        ("Day-ahead energy cost (USD)", [p.energy_cost_usd for p in schedules.values()], 2),
        ("Peak demand proxy (USD)", [p.peak_cost_usd for p in schedules.values()], 2),
        ("Switching cost (USD)", [p.switching_cost_usd for p in schedules.values()], 2),
        ("Total cost (USD)", [p.total_cost_usd for p in schedules.values()], 2),
        ("Grid energy (MWh)", [p.grid_mwh for p in schedules.values()], 2),
        ("Peak-window grid energy (MWh)", [p.peak_window_mwh for p in schedules.values()], 2),
        ("Peak grid draw (MW)", [p.peak_mw for p in schedules.values()], 2),
        ("Total batch ramp (MW)", [p.batch_ramp_mw for p in schedules.values()], 2),
        ("Max indoor temperature (deg C)", [p.indoor_c.max() for p in schedules.values()], 2),
        ("Daily PUE", [p.daily_pue for p in schedules.values()], 3),
    )
    scenario = schedules["FCFS"].scenario
    settings = scenario.settings
    print("ERCOT North (Dallas-Fort Worth) | synthetic summer peak day (CDT)")
    print(f"Day-ahead price {scenario.price_usd_per_mwh.min():g}-{scenario.price_usd_per_mwh.max():g} USD/MWh"
          f" | Outdoor {scenario.ambient_c.min():g}-{scenario.ambient_c.max():g} deg C"
          f" | Peak-price window {settings.peak_start:02d}:00-{settings.peak_end:02d}:00 CDT")
    print(f"Nominal mean peak/off-peak price ratio {scenario.peak_price_ratio:.3f}"
          f" | Peak demand proxy {settings.peak_penalty_usd_per_mw:g} USD/MW-day"
          f" | Switching {settings.switching_usd_per_mw:g} USD/MW of batch change\n")
    print(f"{'Metric':<32}" + "".join(f"{name:>17}" for name in schedules))
    print("-" * (32 + 17 * len(schedules)))
    for label, values, decimals in rows:
        print(f"{label:<32}" + "".join(f"{value:>17,.{decimals}f}" for value in values))
    fcfs, oracle = schedules["FCFS"], schedules["Optimized"]
    result = savings(fcfs, oracle)
    print(f"Optimized vs FCFS: {result.cost_pct:.2f}% total cost savings, {result.peak_mw:.2f} MW peak reduction.")
    print(f"All four completed {oracle.batch_mw.sum() * STEP_H:.2f} MWh of batch work by deadline.")


def print_validation(check: Validation, solution: Optimization, phase: ThermalPhase) -> None:
    plan = solution.schedule
    print("\nValidation and shadow prices")
    print(f"Thermal-cap relaxation: lower bound {check.relaxed.total_cost_usd:,.2f} USD, "
          f"gap {check.gap_pct:.2f}% of Optimized cost, relaxed max {check.relaxed.indoor_c.max():.2f} deg C.")
    print(f"Flat tariff: unrestricted savings {check.flat_unrestricted_pct:.2f}%. At fixed 27C with peak and "
          f"switching weights zero, COP-only savings {check.flat_variable_cop_usd:.2f} USD "
          f"(constant COP {abs(check.flat_constant_cop_usd):.2f}).")
    print(f"Zero batch: FCFS and common-thermostat LP both {check.zero_batch_fcfs_usd:,.2f} USD. "
          f"Unrestricted cooling costs {check.zero_batch_unrestricted_usd:,.2f} USD. Equilibrium equality passed.")
    prices = solution.temperature_shadow
    active = np.flatnonzero(prices > TOL)
    if active.size:
        print("27C hourly shadow prices (USD/deg C, CDT): "
              + ", ".join(f"{hour:02d}:00={prices[hour]:.3f}" for hour in active))
        print(f"Common thermal cap: {prices.sum():.3f} USD/deg C "
              f"(finite difference {check.temperature_shadow_fd:.3f}).")
    s = plan.scenario.settings
    print(f"Nominal grid cap {s.grid_cap_mw:.2f} MW: headroom {s.grid_cap_mw - plan.peak_mw:.2f} MW, "
          f"shadow {solution.grid_shadow.sum():.3f} USD/MW.")
    print(f"Binding grid-cap test at {check.tight_grid_cap_mw:.3f} MW: "
          f"{check.tight_grid_shadow:.3f} USD/MW (finite difference {check.tight_grid_shadow_fd:.3f}).")
    if phase.first_binding_hour is not None:
        print(f"Thermal phase: first interior 27C contact at {phase.first_binding_hour:02d}:00 CDT on the nominal day.")
    print(f"Extrapolated heat stress: feasible at +{phase.feasible_shift_c:.3f}C, "
          f"infeasible at +{phase.infeasible_shift_c:.3f}C uniform outdoor shift "
          f"(outdoor maximum about {plan.scenario.ambient_c.max() + phase.infeasible_shift_c:.1f}C).")
    if phase.relaxed_peak_c is not None:
        print(f"Without the interior ceiling that stress case is feasible at {phase.relaxed_peak_c:.2f}C max indoor.")

    toy = check.toy
    print("\nHand-checkable toy | 3 hours, 2 jobs, 1 MW batch pool, COP 3, indoor 27C")
    print("Job A: [0,2), 1 MWh. Job B: [1,3), 1 MWh. Fixed IT: 1 MW each hour.")
    print(f"{'Hour':<24}{0:>10}{1:>10}{2:>10}")
    print(f"{'Price (USD/MWh)':<24}" + "".join(f"{price:>10.0f}" for price in toy.scenario.price_usd_per_mwh))
    for label, values in (("Job A (MW)", toy.job_mw[0]), ("Job B (MW)", toy.job_mw[1]),
                          ("Cooling (MW thermal)", toy.cooling_mw_th)):
        print(f"{label:<24}" + "".join(f"{value:>10.0f}" for value in values))
    print(f"{'Grid draw (MW)':<24}{'8/3':>10}{'4/3':>10}{'8/3':>10}")
    print(f"Delivered 1 + 1 = 2 MWh batch. IT 5 + cooling 5/3 = grid 20/3 MWh. Cost {toy.total_cost_usd:.0f} USD.")


def print_sweeps(sweeps: Sweeps, mpc: MPCComparison) -> None:
    print("\nRubric sweeps")
    best = int(np.argmax(sweeps.flex_savings_pct))
    print(f"Flex share 0-50%: best sampled savings {sweeps.flex_savings_pct[best]:.2f}% at "
          f"{sweeps.flex_share[best]:.0%} share. At 50% savings are {sweeps.flex_savings_pct[-1]:.2f}%.")
    premium = sweeps.price_ratio >= 1
    premium_savings = sweeps.price_savings_pct[premium]
    # The fixed schedule's absolute savings are affine in the ratio. Positive endpoints
    # certify positive savings throughout the interval, even before re-optimizing.
    fixed_endpoints = sweeps.fixed_plan_savings_pct[premium][[0, -1]]
    if np.min(fixed_endpoints) > TOL:
        print(f"Mean peak/off-peak price ratio {sweeps.price_ratio[premium][0]:.2f}-{sweeps.price_ratio[-1]:.2f}: "
              f"no re-optimized breakeven. Sampled savings "
              f"{premium_savings.min():.2f}-{premium_savings.max():.2f}%.")
    if sweeps.fixed_plan_breakeven is not None:
        print(f"Fixed nominal plan breakeven: mean peak/off-peak price ratio = {sweeps.fixed_plan_breakeven:.3f}.")
    print(f"Thermal mass {sweeps.thermal_mass[0]:.1f}-{sweeps.thermal_mass[-1]:.1f} MWh/deg C: "
          f"stored cooling at 14:00 CDT is {sweeps.stored_heat_mwh_th[0]:.2f} to "
          f"{sweeps.stored_heat_mwh_th[-1]:.2f} MWh thermal at the mass endpoints.")
    print(f"Switching weight {sweeps.switching_weights[0]:g}-{sweeps.switching_weights[-1]:g} USD/MW: "
          f"ramp {sweeps.batch_ramp_mw[0]:.2f} -> {sweeps.batch_ramp_mw[-1]:.2f} MW, "
          f"energy + peak cost {sweeps.utility_cost_usd[0]:,.2f} -> {sweeps.utility_cost_usd[-1]:,.2f} USD.")
    print(f"\nRolling MPC (W={MPC_WINDOW}, {mpc.cost_usd.shape[1]} draws/level, seed {SEED + 1})"
          f" | oracle {mpc.oracle_usd:,.2f} USD")
    print("Eta (deg C/lead h)      Median cost          IQR (USD)      Gap vs oracle")
    for eta, costs in zip(mpc.eta_c, mpc.cost_usd, strict=True):
        q1, median, q3 = quartiles(costs)
        print(f"{eta:>8.2f}                {median:>10,.2f}         [{q1:,.2f}, {q3:,.2f}]"
              f"          {100 * (median / mpc.oracle_usd - 1):>5.2f}%")


def print_sweep_points(sweeps: Sweeps) -> None:
    print("\nFlexible share    Cost savings (%)")
    for share, saving in zip(sweeps.flex_share, sweeps.flex_savings_pct, strict=True):
        print(f"{share:>12.0%}{saving:>20.3f}")

    print("\nPrice ratio    Re-optimized savings (%)    Fixed-plan savings (%)")
    for ratio, updated, fixed in zip(sweeps.price_ratio, sweeps.price_savings_pct,
                                     sweeps.fixed_plan_savings_pct, strict=True):
        print(f"{ratio:>11.3f}{updated:>28.3f}{fixed:>25.3f}")

    print("\nC_th (MWh_th/deg C)    Cooling at 14:00 CDT (deg C below 27)    Stored cooling (MWh_th)")
    for mass, drop, stored in zip(sweeps.thermal_mass, sweeps.precooling_c,
                                   sweeps.stored_heat_mwh_th, strict=True):
        print(f"{mass:>19.2f}{drop:>40.3f}{stored:>28.3f}")

    print("\nSwitch weight (USD/MW)    Batch ramp (MW)    Energy + peak cost (USD)")
    for weight, ramp, cost in zip(sweeps.switching_weights, sweeps.batch_ramp_mw,
                                  sweeps.utility_cost_usd, strict=True):
        print(f"{weight:>22.2f}{ramp:>19.3f}{cost:>28,.2f}")


def main() -> None:
    scenario = nominal_scenario()
    solution = solve_oracle(scenario)
    fcfs = run_fcfs(scenario)
    oracle = solution.schedule
    schedules = {"FCFS": fcfs, "Flat": run_flat(scenario), "StaticCoolingLP": run_static_cooling(scenario),
                 "Optimized": oracle}
    print_comparison(schedules)
    print_validation(run_validation(scenario, solution), solution, thermal_phase(scenario, oracle))

    heatwaves = heatwave_sweep(scenario)
    print("\nHeatwave sweep")
    print(f"{'Outdoor shift':<16} {'Cost savings':>14} {'Peak reduction':>16}")
    for shift, result in heatwaves.items():
        print(f"{shift:>+5.0f} deg C {result.cost_pct:>17.2f}% {result.peak_mw:>13.2f} MW")

    mc = run_monte_carlo(scenario)
    print(f"\nMonte Carlo ({mc.cost_pct.size} paired trials, seed {SEED})")
    for label, values, unit in (("Cost savings", mc.cost_pct, "%"), ("Peak reduction", mc.peak_mw, "MW")):
        q1, median, q3 = quartiles(values)
        print(f"{label:<16} median {median:.2f} {unit:<2} | IQR [{q1:.2f}, {q3:.2f}] {unit}")

    sweeps = rubric_sweeps(scenario, fcfs, oracle)
    mpc = mpc_comparison(scenario, oracle)
    print_sweeps(sweeps, mpc)
    print_sweep_points(sweeps)
    save_plots(fcfs, oracle, heatwaves, mc, sweeps, mpc, Path(__file__).resolve().parent / "outputs")
    print("\nAll scored schedules passed physical and deadline validation. Five figures saved (PNG and PDF).")


if __name__ == "__main__":
    main()
