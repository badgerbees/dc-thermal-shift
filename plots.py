"""Publication figures with a headless backend and vector PDF exports."""

from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

from config import AMBIENT_SHIFT_LIMIT_C, COP_DEGRADATION_LIMIT, HOURS, FloatArray, Settings
from model import Schedule
from sensitivity import MPCComparison, MonteCarlo, Savings, Sweeps, quartiles

HOUR_EDGES = np.arange(HOURS + 1)
IT = "#315578"
BATCH = "#4893BB"
COOLING = "#59AE9B"
PARASITIC = "#B4C0CB"
OPTIMIZED = "#156A60"
FCFS = "#456581"
AMBIENT = "#A24B20"
PEAK_WINDOW = "#F5DFC6"
PRICE = "#78518A"
INK = "#192C3D"
STYLE = {
    "font.size": 10, "text.color": INK, "axes.labelcolor": INK,
    "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#A9B7C2", "axes.axisbelow": True, "grid.color": "#DCE4EA",
    "grid.linewidth": 0.7, "xtick.color": INK, "ytick.color": INK,
    "legend.frameon": False, "pdf.fonttype": 42,
}


def _save(figure: Figure, folder: Path, name: str) -> None:
    figure.savefig(folder / f"{name}.png", dpi=300, bbox_inches="tight")
    figure.savefig(folder / f"{name}.pdf", bbox_inches="tight")
    plt.close(figure)


def save_cooling_validation_plot(folder: Path, outdoor_c: FloatArray, measured_kw: FloatArray,
                                 predictions: dict[str, FloatArray]) -> None:
    """Compare holdout means over the same hours in each outdoor temperature bin."""
    bin_width = 4
    lower_edges = bin_width * np.floor(outdoor_c / bin_width)
    bins = [edge for edge in np.unique(lower_edges) if np.count_nonzero(lower_edges == edge) >= 24]
    masks = [lower_edges == edge for edge in bins]
    with plt.rc_context(STYLE):
        figure, ax = plt.subplots(figsize=(8.1, 2.9), layout="constrained")
        series = {"Measured": measured_kw, **predictions}
        for (label, values), color, linestyle, marker in zip(
            series.items(), (INK, FCFS, OPTIMIZED, AMBIENT), ("-", ":", "--", "-."),
            ("o", "v", "s", "D"), strict=True,
        ):
            ax.plot(bins, [values[mask].mean() for mask in masks], label=label,
                    color=color, linestyle=linestyle, marker=marker, linewidth=1.6, markersize=4)
        ax.set_xticks(bins, [f"[{edge:g}, {edge + bin_width:g})" for edge in bins])
        ax.set(xlabel="Outdoor temperature bin (°C)", ylabel="Mean cooling-system draw (kW)")
        ax.grid(axis="y")
        ax.legend(ncol=2, fontsize=9)
        _save(figure, folder, "07_cooling_validation")


def _hour_axis(ax: Axes, settings: Settings) -> None:
    ax.axvspan(settings.peak_start, settings.peak_end, color=PEAK_WINDOW, zorder=0)
    ax.set_xlim(0, HOURS)
    ax.set_xticks(np.arange(0, HOURS + 1, 3), [f"{h:02d}:00" for h in range(0, HOURS + 1, 3)])
    ax.grid(axis="y")


def _load_figure(fcfs: Schedule, optimized: Schedule) -> Figure:
    s = fcfs.scenario.settings
    figure, (*axes, prices) = plt.subplots(3, 1, figsize=(9.6, 7.2), sharex=True, layout="constrained",
                                            height_ratios=(1, 1, 0.65))
    figure.suptitle("ERCOT North | 24-hour facility load and day-ahead prices", fontsize=16, fontweight="bold")
    ymax = max(fcfs.peak_mw, optimized.peak_mw) * 1.15
    for ax, schedule, title in zip(axes, (fcfs, optimized), ("FCFS", "Optimized"), strict=True):
        _hour_axis(ax, s)
        ax.set(title=f"{title}  ·  peak {schedule.peak_mw:.2f} MW", ylabel="Grid draw (MW)", ylim=(0, ymax))
        bottom = np.zeros(HOURS)
        for power, color in (
            (schedule.scenario.fixed_it_mw, IT), (schedule.batch_mw, BATCH),
            (schedule.parasitic_mw, PARASITIC), (schedule.cooling_mw, COOLING),
        ):
            ax.stairs(bottom + power, HOUR_EDGES, baseline=bottom, fill=True, color=color, linewidth=0)
            bottom += power

        ambient = schedule.scenario.ambient_c
        outdoor = ax.twinx()
        outdoor.stairs(ambient, HOUR_EDGES, baseline=None, color=AMBIENT, linestyle="--", linewidth=1.8)
        outdoor.set(ylabel="Outdoor (°C)", ylim=(ambient.min() - 9, ambient.max() + 2))
        outdoor.set_yticks(MaxNLocator(nbins=5, integer=True).tick_values(ambient.min(), ambient.max()))
        outdoor.tick_params(axis="y", colors=AMBIENT)
        outdoor.yaxis.label.set_color(AMBIENT)

    _hour_axis(prices, s)
    prices.stairs(fcfs.scenario.price_usd_per_mwh, HOUR_EDGES, baseline=None, color=PRICE, linewidth=2.1)
    prices.set(xlabel="Time (CDT)", ylabel="Day-ahead price\n($/MWh)")
    figure.legend(
        handles=[Patch(color=c, label=name) for c, name in (
            (IT, "Fixed IT"), (BATCH, "Batch IT"), (PARASITIC, "Parasitics"), (COOLING, "Cooling"),
        )] + [Line2D([], [], color=AMBIENT, linestyle="--", label="Outdoor temperature"),
              Patch(color=PEAK_WINDOW, label="Peak-price window")],
        ncols=6, loc="outside lower center", fontsize=9,
    )
    return figure


def _thermal_figure(fcfs: Schedule, optimized: Schedule) -> Figure:
    s = fcfs.scenario.settings
    figure, (temperature, pue) = plt.subplots(2, 1, sharex=True, figsize=(9.3, 6.4), layout="constrained")
    figure.suptitle("ERCOT North | Indoor temperature and hourly PUE", fontsize=16, fontweight="bold")
    for ax in (temperature, pue):
        _hour_axis(ax, s)
    temperature.axhline(s.max_indoor_c, color="#A52D40", linestyle="--", linewidth=1.3,
                        label=f"{s.max_indoor_c:g}°C ceiling")
    for schedule, name, color in ((fcfs, "FCFS", FCFS), (optimized, "Optimized", OPTIMIZED)):
        temperature.plot(HOUR_EDGES, schedule.indoor_c, color=color, marker="o", markersize=3,
                         linewidth=1.7, label=name)
        pue.stairs(schedule.hourly_pue, HOUR_EDGES, baseline=None, color=color, linewidth=1.8)
    temperature.set(ylabel="Indoor temperature (°C)", ylim=(s.min_indoor_c - 0.5, s.max_indoor_c + 1.25))
    temperature.legend(loc="upper left", ncols=4,
                       handles=[*temperature.lines, Patch(color=PEAK_WINDOW, label="Peak-price window")])
    low_hour = int(np.argmin(optimized.indoor_c[:s.peak_start + 1]))
    low_temp = optimized.indoor_c[low_hour]
    if low_temp < s.thermostat_c - 0.1:
        temperature.annotate(f"Pre-cooling to {low_temp:.1f}°C", xy=(low_hour, low_temp),
                             xytext=(-16, 18), textcoords="offset points", ha="right",
                             arrowprops={"arrowstyle": "-", "color": OPTIMIZED}, color=OPTIMIZED)
    pue.set(xlabel="Time (CDT)", ylabel="PUE (grid / IT)")
    return figure


def _heatmap(ax: Axes, mc: MonteCarlo) -> None:
    x = np.linspace(-AMBIENT_SHIFT_LIMIT_C, AMBIENT_SHIFT_LIMIT_C, 6)
    y = np.linspace(0.0, COP_DEGRADATION_LIMIT * 100, 6)
    degradation_pct = 100 * mc.cop_degradation
    cells = np.full((5, 5), np.nan)
    counts = np.zeros_like(cells, dtype=int)
    for row in range(5):
        for col in range(5):
            mask = ((x[col] <= mc.ambient_shift_c) & (mc.ambient_shift_c < x[col + 1])
                    & (y[row] <= degradation_pct) & (degradation_pct < y[row + 1]))
            counts[row, col] = mask.sum()
            if counts[row, col]:
                cells[row, col] = np.median(mc.cost_pct[mask])
    mesh = ax.pcolormesh(x, y, cells, cmap="viridis", edgecolors="white", linewidth=0.8)
    ax.figure.colorbar(mesh, ax=ax, label="Median savings (%)", pad=0.025)
    for row, col in zip(*np.nonzero(counts), strict=True):
        value = cells[row, col]
        color = "white" if mesh.norm(value) < 0.55 else INK
        ax.text((x[col] + x[col + 1]) / 2, (y[row] + y[row + 1]) / 2,
                f"{value:.2f}\n(n={counts[row, col]})", ha="center", va="center", fontsize=8, color=color)
    ax.set(title="Monte Carlo cost savings", xlabel="Mean outdoor shift (°C)", ylabel="COP loss (%)",
           xticks=x, yticks=y)


def _histogram(ax: Axes, values: FloatArray, metric: str, unit: str, color: str) -> None:
    q1, median, q3 = quartiles(values)
    ax.hist(values, bins=20, color=color, alpha=0.81, edgecolor="white")
    ax.axvspan(q1, q3, color=INK, alpha=0.12, linewidth=0)
    ax.axvline(median, color=INK, linewidth=1.6, linestyle="--", label=f"Median {median:.2f} {unit}")
    ax.set(xlabel=f"{metric} ({unit})", ylabel="Trials")
    ax.legend(loc="upper right")
    ax.grid(axis="y")


def _sensitivity_figure(heatwaves: dict[float, Savings], mc: MonteCarlo) -> Figure:
    figure = plt.figure(figsize=(10.6, 7.5), layout="constrained")
    layout = figure.add_gridspec(2, 2)
    figure.suptitle(f"ERCOT North | Heatwave sensitivity and Monte Carlo ({mc.cost_pct.size} trials)",
                    fontsize=16, fontweight="bold")
    _heatmap(figure.add_subplot(layout[0, 0]), mc)
    heatwave_layout = layout[0, 1].subgridspec(2, 1)
    cost_ax = figure.add_subplot(heatwave_layout[0])
    peak_ax = figure.add_subplot(heatwave_layout[1], sharex=cost_ax)
    shifts = list(heatwaves)
    cost_ax.plot(shifts, [v.cost_pct for v in heatwaves.values()], "o-", color=OPTIMIZED)
    peak_ax.plot(shifts, [v.peak_mw for v in heatwaves.values()], "s--", color=FCFS)
    cost_ax.set(title="Uniform heatwave sweep", ylabel="Cost savings (%)")
    cost_ax.tick_params(labelbottom=False)
    peak_ax.set(xlabel="Outdoor shift (°C)", ylabel="Peak reduction (MW)", xticks=shifts)
    for ax in (cost_ax, peak_ax):
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.grid(axis="y")
    _histogram(figure.add_subplot(layout[1, 0]), mc.cost_pct, "Cost savings", "%", OPTIMIZED)
    _histogram(figure.add_subplot(layout[1, 1]), mc.peak_mw, "Peak reduction", "MW", FCFS)
    return figure


def _rubric_figure(sweeps: Sweeps) -> Figure:
    figure, (flex, tariff, mass) = plt.subplots(1, 3, figsize=(13.4, 4.4), layout="constrained")
    figure.suptitle("ERCOT North | Workload flexibility, price spread and thermal storage",
                    fontsize=16, fontweight="bold")
    flex.plot(100 * sweeps.flex_share, sweeps.flex_savings_pct, "o-", color=OPTIMIZED)
    flex.set(title="Flexible IT share", xlabel="Share of daily IT energy (%)", ylabel="Cost savings vs. FCFS (%)")
    best = int(np.argmax(sweeps.flex_savings_pct))
    flex.scatter(100 * sweeps.flex_share[best], sweeps.flex_savings_pct[best], color=AMBIENT, zorder=3)
    flex.set_ylim(bottom=0)

    tariff.axvspan(sweeps.price_ratio[0], 1.0, color=PEAK_WINDOW, zorder=0)
    tariff.axhline(0, color=INK, linewidth=0.8)
    tariff.plot(sweeps.price_ratio, sweeps.price_savings_pct, "o-", color=OPTIMIZED,
                markersize=3.5, label="Re-optimized")
    tariff.plot(sweeps.price_ratio, sweeps.fixed_plan_savings_pct, "--", color=FCFS, label="Fixed nominal plan")
    root = sweeps.fixed_plan_breakeven
    if root is not None and sweeps.price_ratio[0] <= root <= sweeps.price_ratio[-1]:
        tariff.scatter(root, 0, color=AMBIENT, zorder=3)
        tariff.annotate(f"{root:.2f}×", (root, 0), xytext=(6, 9), textcoords="offset points", color=AMBIENT)
    tariff.set(title="Price-ratio breakeven", xlabel="Mean peak / off-peak price ratio", ylabel="Cost savings vs. FCFS (%)")
    tariff.legend(loc="lower right", bbox_to_anchor=(1, 0.08), fontsize=8)

    mass.plot(sweeps.thermal_mass, sweeps.stored_heat_mwh_th, "o-", color=OPTIMIZED)
    mass.set(title="Pre-cooling at 14:00 CDT", xlabel="Thermal mass (MWhₜₕ/°C)",
             ylabel="Thermal energy below 27°C (MWhₜₕ)")
    for ax in (flex, tariff, mass):
        ax.grid(axis="y")
    return figure


def _mpc_pareto_figure(mpc: MPCComparison, sweeps: Sweeps) -> Figure:
    figure, (forecast, pareto) = plt.subplots(1, 2, figsize=(10.8, 4.7), layout="constrained")
    figure.suptitle("ERCOT North | Rolling MPC and switching-cost tradeoff", fontsize=16, fontweight="bold")
    q1, median, q3 = np.percentile(mpc.cost_usd, [25, 50, 75], axis=1)
    forecast.axhline(mpc.oracle_usd, color=FCFS, linestyle="--", label="24-hour oracle")
    forecast.fill_between(mpc.eta_c, q1, q3, color=OPTIMIZED, alpha=0.22)
    forecast.plot(mpc.eta_c, median, "o-", color=OPTIMIZED, label="4-hour MPC median")
    forecast.set(title="Forecast noise", xlabel="Noise growth η (°C per lead hour)",
                 ylabel="Total modeled cost (USD)")
    forecast.legend(loc="center left", bbox_to_anchor=(0.02, 0.84), fontsize=8)
    inset = forecast.inset_axes([0.42, 0.34, 0.53, 0.40])
    inset.fill_between(mpc.eta_c, q1, q3, color=OPTIMIZED, alpha=0.22)
    inset.plot(mpc.eta_c, median, "o-", color=OPTIMIZED, markersize=3)
    inset.set(title="MPC median and IQR", xticks=[0, 0.5, 1.0])
    inset.yaxis.set_major_locator(MaxNLocator(nbins=3))
    inset.ticklabel_format(axis="y", useOffset=False)
    inset.tick_params(labelsize=8)
    inset.title.set_fontsize(8)

    ramp, cost, weights = sweeps.batch_ramp_mw, sweeps.utility_cost_usd, sweeps.switching_weights
    pareto.plot(ramp, cost, "o-", color=OPTIMIZED)
    for i, offset in ((0, (-5, 8)), (3, (4, 9)), (5, (7, 5)), (-1, (7, -1))):
        pareto.annotate(f"w={weights[i]:g}", (ramp[i], cost[i]), xytext=offset, textcoords="offset points",
                        ha="right" if i == 0 else "left", fontsize=8)
    pareto.set(title="Switching penalty Pareto curve", xlabel="Total batch ramp (MW)",
               ylabel="Energy + peak cost (USD)")
    for ax in (forecast, pareto):
        ax.grid(axis="y")
    return figure


def save_plots(
    fcfs: Schedule, optimized: Schedule, heatwaves: dict[float, Savings], mc: MonteCarlo,
    sweeps: Sweeps, mpc: MPCComparison, folder: Path,
) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        _save(_load_figure(fcfs, optimized), folder, "01_load_curves")
        _save(_thermal_figure(fcfs, optimized), folder, "02_thermal_pue")
        _save(_sensitivity_figure(heatwaves, mc), folder, "03_sensitivity")
        _save(_rubric_figure(sweeps), folder, "04_rubric_sweeps")
        _save(_mpc_pareto_figure(mpc, sweeps), folder, "05_mpc_and_pareto")


def save_historical_plot(
    dates: list[date], oracle_vs_static: FloatArray, oracle_vs_thermostat: FloatArray,
    day_ahead_vs_static: FloatArray, mpc_vs_static: FloatArray, receding_day_vs_static: FloatArray, folder: Path,
) -> None:
    with plt.rc_context(STYLE):
        figure, (oracle, causal) = plt.subplots(2, 1, figsize=(9.3, 6.3), sharex=True, layout="constrained")
        figure.suptitle("September 2026 ERCOT North replay | modeled savings by day",
                        fontsize=16, fontweight="bold")
        for ax in (oracle, causal):
            ax.axvspan(mdates.date2num(date(2026, 9, 23)) - 0.5,
                       mdates.date2num(date(2026, 9, 27)) + 0.5, facecolor="#EEF0F2", zorder=0)
            ax.axhline(0, color=INK, linewidth=0.8)
            ax.set_ylabel("Total cost savings (%)")
            ax.grid(axis="y")

        oracle.scatter(dates, oracle_vs_static, marker="o", color=OPTIMIZED, label="vs. StaticCoolingLP")
        oracle.scatter(dates, oracle_vs_thermostat, marker="d", color=FCFS, label="vs. matched ThermostatLP")
        oracle.set_title("Full-day optimizer with observed temperatures", loc="left")
        oracle.legend(loc="upper right", bbox_to_anchor=(1, 1.03), ncols=2)
        oracle.margins(y=0.21)
        causal.scatter(dates, day_ahead_vs_static, marker="d", color=FCFS, label="Day-ahead thermostat")
        causal.scatter(dates, mpc_vs_static, marker="s", color=AMBIENT, label="MPC4Persistence")
        causal.scatter(dates, receding_day_vs_static, marker="o", color=OPTIMIZED, label="RecedingDayLP")
        causal.set_title("Policies using only available data vs. StaticCoolingLP", loc="left")
        causal.legend(loc="lower left", bbox_to_anchor=(0, -0.015), ncols=3)
        causal.margins(y=0.21)
        causal.set(xlabel="Calendar day in September (CDT)",
                   xlim=(mdates.date2num(date(2026, 9, 1)) - 0.8, mdates.date2num(date(2026, 9, 30)) + 0.8))
        causal.xaxis.set_major_locator(mdates.DayLocator(bymonthday=[1, 5, 10, 15, 20, 25, 30]))
        causal.xaxis.set_major_formatter(mdates.DateFormatter("%d"))
        _save(figure, folder, "06_historical_replay")
