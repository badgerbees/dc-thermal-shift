"""Compare two causal receding-day policies under the same price and weather information."""

import csv
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path

import numpy as np

from historical import load_observed_days
from model import TOL
from sensitivity import quartiles, run_forecast_mpc


@dataclass(frozen=True)
class Comparison:
    day: date
    peak_rate: float
    switch_rate: float
    thermostat_usd: float
    flexible_usd: float
    energy_savings_usd: float
    peak_savings_usd: float
    switching_savings_usd: float

    @property
    def savings_usd(self) -> float:
        return self.thermostat_usd - self.flexible_usd


def compare() -> dict[str, list[Comparison]]:
    days = load_observed_days()
    nominal_peak = days[0].scenario.settings.peak_penalty_usd_per_mw
    nominal_switch = days[0].scenario.settings.switching_usd_per_mw
    modes = {
        "Energy only": (0.0, 0.0),
        "No peak proxy": (0.0, nominal_switch),
        "Half peak proxy": (nominal_peak / 2, nominal_switch),
        "Nominal": (nominal_peak, nominal_switch),
        "Double peak proxy": (2 * nominal_peak, nominal_switch),
    }
    results: dict[str, list[Comparison]] = {name: [] for name in modes}
    for name, (peak, switch) in modes.items():
        for day in days:
            settings = replace(day.scenario.settings, peak_penalty_usd_per_mw=peak, switching_usd_per_mw=switch)
            case = replace(day.scenario, settings=settings)
            forecast = np.repeat(case.ambient_c[:, None], case.hours, axis=1)
            try:
                thermostat = run_forecast_mpc(case, forecast, hold_thermostat=True)
                flexible = run_forecast_mpc(case, forecast)
            except (RuntimeError, ValueError) as exc:
                raise RuntimeError(f"{name} failed on {day.day}: {exc}") from exc
            result = Comparison(day.day, peak, switch, thermostat.total_cost_usd, flexible.total_cost_usd,
                                thermostat.energy_cost_usd - flexible.energy_cost_usd,
                                thermostat.peak_cost_usd - flexible.peak_cost_usd,
                                thermostat.switching_cost_usd - flexible.switching_cost_usd)
            if abs(result.savings_usd - result.energy_savings_usd - result.peak_savings_usd
                   - result.switching_savings_usd) > TOL:
                raise ValueError(f"Cost decomposition does not balance on {day.day} ({name}).")
            results[name].append(result)
    return results


def publish(results: dict[str, list[Comparison]], folder: Path) -> None:
    lines = [
        "September 2026 | receding-day pre-cooling vs. matched receding-day thermostat",
        "Both policies use all remaining day-ahead prices and the same temperature persistence forecast.",
        "Savings are simulated realized costs of the thermostat policy minus flexible cooling.",
        "All schedules passed the same deadline, feeder, and thermal checks.",
        "",
        (f"{'Case':<19}{'Peak $/MW-day':>14}{'Switch $/MW':>13}{'Median %':>11}"
         f"{'Median USD':>13}{'IQR USD':>21}{'Mean USD':>13}{'Wins':>8}"),
    ]
    for case, records in results.items():
        dollars = np.array([row.savings_usd for row in records])
        percent = 100 * dollars / np.array([row.thermostat_usd for row in records])
        q1, median, q3 = quartiles(dollars)
        lines.append(f"{case:<19}{records[0].peak_rate:>14,.2f}{records[0].switch_rate:>13,.2f}"
                     f"{np.median(percent):>10.2f}%{median:>13,.2f}{f'{q1:,.2f} to {q3:,.2f}':>21}"
                     f"{dollars.mean():>13,.2f}{int(np.count_nonzero(dollars > TOL)):>5}/{len(records)}")

    nominal = results["Nominal"]
    nominal_savings = np.array([row.savings_usd for row in nominal])
    lines.extend((
        "", "Nominal cost decomposition (mean USD per replayed day)",
        f"Energy {np.mean([r.energy_savings_usd for r in nominal]):.2f}; "
        f"peak proxy {np.mean([r.peak_savings_usd for r in nominal]):.2f}; "
        f"switching {np.mean([r.switching_savings_usd for r in nominal]):.2f}.",
        f"Mean break-even added cost: {nominal_savings.mean():.2f} USD per replayed day.",
        f"Daily savings range: {nominal_savings.min():.2f} to {nominal_savings.max():.2f} USD.",
        "", "Added daily cost (USD)    Days with positive net savings",
    ))
    for overhead in (0, 25, 50, 75, 100, 150):
        lines.append(f"{overhead:>22,.2f}    {int(np.count_nonzero(nominal_savings > overhead + TOL)):>2}/{len(nominal)}")
    folder.mkdir(parents=True, exist_ok=True)
    summary = "\n".join(lines) + "\n"
    (folder / "deployment_summary.txt").write_text(summary, encoding="utf-8")
    print(summary, end="")
    with (folder / "deployment_daily.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(("case", "date_cdt", "peak_usd_per_mw_day", "switch_usd_per_mw", "thermostat_total_usd",
                         "flexible_total_usd", "energy_savings_usd", "peak_savings_usd", "switching_savings_usd",
                         "total_savings_usd"))
        for label, records in results.items():
            for row in records:
                writer.writerow((label, row.day, row.peak_rate, row.switch_rate,
                                 *(f"{dollars:.8f}" for dollars in (
                                     row.thermostat_usd, row.flexible_usd, row.energy_savings_usd,
                                     row.peak_savings_usd, row.switching_savings_usd, row.savings_usd,
                                 ))))


if __name__ == "__main__":
    publish(compare(), Path(__file__).parent / "outputs")
