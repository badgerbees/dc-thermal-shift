"""Replay the September 2026 ERCOT North / DFW observations with fixed site inputs."""

import csv
from dataclasses import dataclass, replace
from datetime import date, datetime
from pathlib import Path

import numpy as np

from baseline import run_fcfs, run_flat, run_static_cooling, thermostat_schedule
from config import HOURS, MPC_WINDOW, Scenario, nominal_scenario
from data.fetch_historical import CDT, HOUR, MAX_WEATHER_AGE, OUTPUT, START, STOP, UNAVAILABLE_DATES
from model import TOL, Schedule, solve_oracle
from plots import save_historical_plot
from sensitivity import quartiles, run_forecast_mpc


@dataclass(frozen=True)
class ObservedDay:
    day: date
    scenario: Scenario
    stale_hours: int


@dataclass(frozen=True)
class Replay:
    day: ObservedDay
    schedules: dict[str, Schedule]
    energy_only_thermostat_usd: float
    energy_only_optimized_usd: float


def load_observed_days(path: Path = OUTPUT) -> list[ObservedDay]:
    """Validate the frozen snapshot and create one 24-hour scenario per complete day."""
    rows: dict[datetime, tuple[float, float, bool]] = {}
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            hour = datetime.fromisoformat(row["hour_start_cdt"])
            published = datetime.fromisoformat(row["price_published_utc"])
            observed = datetime.fromisoformat(row["weather_observed_utc"])
            midnight = hour.replace(hour=0, minute=0, second=0, microsecond=0)
            price, ambient = float(row["price_usd_per_mwh"]), float(row["ambient_c"])
            if (hour.utcoffset() != CDT.utcoffset(None) or hour in rows
                    or not 0 <= (hour - observed).total_seconds() <= MAX_WEATHER_AGE.total_seconds()
                    or published >= midnight or not np.all(np.isfinite([price, ambient]))):
                raise ValueError(f"Bad timestamp, duplicate, late publication, or value at {hour}.")
            rows[hour] = price, ambient, hour - observed >= HOUR

    nominal = nominal_scenario()
    expected = {START + i * HOUR for i in range(int((STOP - START) / HOUR))
                if (START + i * HOUR).astimezone(CDT).date().isoformat() not in UNAVAILABLE_DATES}
    if rows.keys() != expected:
        raise ValueError("The joined dataset does not match the frozen September 2026 calendar.")
    complete_days = sorted({stamp.astimezone(CDT).date() for stamp in expected})
    observed_days = []
    for day in complete_days:
        midnight = datetime(day.year, day.month, day.day, tzinfo=CDT)
        price, ambient, stale = zip(*(rows[midnight + hour * HOUR] for hour in range(HOURS)), strict=True)
        case = replace(nominal, price_usd_per_mwh=np.array(price), ambient_c=np.array(ambient))
        observed_days.append(ObservedDay(day, case, sum(stale)))
    return observed_days


def run_replay(days: list[ObservedDay]) -> list[Replay]:
    results = []
    for day in days:
        case = day.scenario
        try:
            thermostat = solve_oracle(case, hold_thermostat=True).schedule
            oracle = solve_oracle(case).schedule
            day_ahead = replace(case, ambient_c=np.full(case.hours, case.ambient_c[0]))
            committed = solve_oracle(day_ahead, hold_thermostat=True).schedule
            mpc = run_forecast_mpc(case, np.repeat(case.ambient_c[:, None], MPC_WINDOW, axis=1))
            receding_day = run_forecast_mpc(case, np.repeat(case.ambient_c[:, None], case.hours, axis=1))
            schedules = {
                "FCFS": run_fcfs(case),
                "Flat": run_flat(case),
                "StaticCoolingLP": run_static_cooling(case),
                "ThermostatLP": thermostat,
                "DayAheadThermostat": thermostat_schedule(case, committed.job_mw),
                "MPC4Persistence": mpc,
                "RecedingDayLP": receding_day,
                "Optimized": oracle,
            }
            energy_case = replace(case, settings=replace(case.settings, peak_penalty_usd_per_mw=0,
                                                          switching_usd_per_mw=0))
            energy_control = solve_oracle(energy_case, hold_thermostat=True).schedule.energy_cost_usd
            energy_opt = solve_oracle(energy_case).schedule.energy_cost_usd
        except (RuntimeError, ValueError) as exc:
            raise RuntimeError(f"Historical replay failed on {day.day}: {exc}") from exc

        if (any(schedule.total_cost_usd < oracle.total_cost_usd - TOL for schedule in schedules.values())
                or schedules["DayAheadThermostat"].total_cost_usd < thermostat.total_cost_usd - TOL
                or energy_opt > energy_control + TOL):
            raise ValueError(f"Optimizer dominance check failed on {day.day}.")
        results.append(Replay(day, schedules, energy_control, energy_opt))
    return results


def summarize(results: list[Replay], out_dir: Path) -> None:
    strategies = tuple(results[0].schedules)
    costs = {name: np.array([r.schedules[name].total_cost_usd for r in results]) for name in strategies}
    peaks = {name: np.array([r.schedules[name].peak_mw for r in results]) for name in strategies}
    energy_control = np.array([r.energy_only_thermostat_usd for r in results])
    energy_opt = np.array([r.energy_only_optimized_usd for r in results])
    comparisons = (
        ("Optimized vs FCFS", costs["FCFS"], costs["Optimized"]),
        ("Optimized vs StaticCoolingLP", costs["StaticCoolingLP"], costs["Optimized"]),
        ("Optimized vs ThermostatLP", costs["ThermostatLP"], costs["Optimized"]),
        ("Energy-only: cooling flexibility", energy_control, energy_opt),
        ("DayAheadThermostat vs Static", costs["StaticCoolingLP"], costs["DayAheadThermostat"]),
        ("DayAheadThermostat vs Flat", costs["Flat"], costs["DayAheadThermostat"]),
        ("Optimized vs DayAheadThermostat", costs["DayAheadThermostat"], costs["Optimized"]),
        ("MPC4Persistence vs Static", costs["StaticCoolingLP"], costs["MPC4Persistence"]),
        ("RecedingDayLP vs Static", costs["StaticCoolingLP"], costs["RecedingDayLP"]),
        ("RecedingDayLP vs 4-hour MPC", costs["MPC4Persistence"], costs["RecedingDayLP"]),
        ("RecedingDayLP vs DayAheadThermostat", costs["DayAheadThermostat"], costs["RecedingDayLP"]),
    )
    lines = [
        "Observed ERCOT LZ_NORTH day-ahead prices and DFW Airport routine temperature | September 2026",
        f"{len(results)}/30 complete days ({len(results) * HOURS} hours); prices missing September 23–27.",
        f"{sum(r.day.stale_hours for r in results)} slots use a routine airport reading 60–90 minutes old.",
        "All dispatched schedules passed physical and deadline checks. Site and jobs are still modeled.",
        "",
        f"{'Policy':<24} {'Median cost (USD)':>18} {'Median peak (MW)':>18} {'Median grid MWh':>17}",
    ]
    for name in strategies:
        grid = np.median([r.schedules[name].grid_mwh for r in results])
        lines.append(f"{name:<24} {np.median(costs[name]):>18,.2f} {np.median(peaks[name]):>18.2f} {grid:>17.2f}")

    lines.extend(("", "Paired results (positive savings favor the candidate over its reference)",
                  f"{'Comparison':<37} {'Median %':>9} {'IQR %':>18} {'Median USD':>12} {'Wins':>6}"))
    savings_pct = {}
    for label, reference, candidate in comparisons:
        differences = reference - candidate
        relative = 100 * differences / reference
        savings_pct[label] = relative
        q1, median, q3 = quartiles(relative)
        lines.append(f"{label:<37} {median:>8.2f}% {f'{q1:.2f}–{q3:.2f}':>18} "
                     f"{np.median(differences):>12,.2f} {int(np.sum(differences > TOL)):>3}/{len(results)}")

    peak_difference = peaks["FCFS"] - peaks["Optimized"]
    q1, median, q3 = quartiles(peak_difference)
    mpc_regret = 100 * (costs["MPC4Persistence"] / costs["Optimized"] - 1)
    mq1, mmedian, mq3 = quartiles(mpc_regret)
    dq1, dmedian, dq3 = quartiles(100 * (costs["RecedingDayLP"] / costs["Optimized"] - 1))
    price_max = max(np.max(r.day.scenario.price_usd_per_mwh) for r in results)
    price_min = min(np.min(r.day.scenario.price_usd_per_mwh) for r in results)
    paired_static = savings_pct["Optimized vs StaticCoolingLP"]
    paired_thermostat = savings_pct["Optimized vs ThermostatLP"]
    paired_mpc = savings_pct["MPC4Persistence vs Static"]
    paired_day_ahead = savings_pct["DayAheadThermostat vs Static"]
    fresh = np.array([r.day.stale_hours == 0 for r in results])
    total_static = 100 * (1 - costs["Optimized"].sum() / costs["StaticCoolingLP"].sum())
    lines.extend((
        "", f"Observed prices: {price_min:.2f}–{price_max:.2f} USD/MWh.",
        f"Optimized vs StaticCoolingLP range: {paired_static.min():.2f}–{paired_static.max():.2f}%; "
        f"pooled savings {total_static:.2f}%.",
        f"Optimized vs FCFS peak reduction: median {median:.2f} MW (IQR {q1:.2f}–{q3:.2f} MW).",
        f"MPC4Persistence gap to Optimized: median {mmedian:.2f}% (IQR {mq1:.2f}–{mq3:.2f}%).",
        f"RecedingDayLP gap to Optimized: median {dmedian:.2f}% (IQR {dq1:.2f}–{dq3:.2f}%).",
        f"MPC4Persistence lost to StaticCoolingLP on {int(np.sum(paired_mpc < -TOL))}/{len(results)} days.",
        f"MPC4Persistence lost to DayAheadThermostat on "
        f"{int(np.sum(costs['MPC4Persistence'] > costs['DayAheadThermostat'] + TOL))}/{len(results)} days.",
        f"Excluding dates with an older airport reading ({int(fresh.sum())} days), median Optimized "
        f"savings are {np.median(paired_static[fresh]):.2f}% vs StaticCoolingLP and "
        f"{np.median(paired_thermostat[fresh]):.2f}% vs ThermostatLP.",
    ))

    out_dir.mkdir(parents=True, exist_ok=True)
    summary = "\n".join(lines) + "\n"
    (out_dir / "historical_summary.txt").write_text(summary, encoding="utf-8")
    print(summary, end="")
    with (out_dir / "historical_daily.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["date_cdt", "min_temp_c", "max_temp_c", "min_price_usd_mwh", "max_price_usd_mwh",
                         "stale_weather_hours", "energy_only_thermostat_usd", "energy_only_optimized_usd",
                         *(f"{name}_{metric}" for name in strategies
                           for metric in ("total_usd", "energy_usd", "peak_mw", "grid_mwh"))])
        for r in results:
            s = r.day.scenario
            writer.writerow([r.day.day, min(s.ambient_c), max(s.ambient_c), min(s.price_usd_per_mwh),
                             max(s.price_usd_per_mwh), r.day.stale_hours, f"{r.energy_only_thermostat_usd:.6f}",
                             f"{r.energy_only_optimized_usd:.6f}",
                             *(f"{value:.6f}" for p in r.schedules.values()
                               for value in (p.total_cost_usd, p.energy_cost_usd, p.peak_mw, p.grid_mwh))])

    save_historical_plot(
        [r.day.day for r in results], paired_static, paired_thermostat, paired_day_ahead, paired_mpc,
        savings_pct["RecedingDayLP vs Static"], out_dir,
    )


if __name__ == "__main__":
    summarize(run_replay(load_observed_days()), Path(__file__).parent / "outputs")
