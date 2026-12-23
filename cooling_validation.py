"""Held-out hourly cooling-power comparison using public NLR ESIF measurements."""

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timedelta
from hashlib import file_digest
from io import TextIOWrapper
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import nnls

from config import SEED, FloatArray, nominal_scenario
from plots import save_cooling_validation_plot

CATALOG = "https://data.nlr.gov/system/files/300/"
ARCHIVES = {
    "power.zip": (
        "1757105566-esif.influx.buildingData.PUE.combined.csv.zip",
        "59e6c0537956b77fb071c6f8211efc3fa4522ca10e5e3d95679aa937627262b1",
    ),
    "outside.zip": (
        "1757105566-esif.influx.buildingData.outside.combined.csv.zip",
        "bda8ed39e759d34541a01024d946a52fabc79896a3687eebcc76e0fba38289cd",
    ),
}
MONTHS = {"Jun": 6, "Jul": 7, "Aug": 8}
YEARS = ("2024", "2025")  # Earlier summer fit, later summer holdout.
MIN_PAIRED_MINUTES = 45
MODELS = ("IT-only overhead", "Steady RC, constant COP", "Steady RC, outdoor COP")
FIRST_SCORING_WEEK = datetime(2025, 6, 16)
CALIBRATION_PERIOD = timedelta(days=14)
SCORING_PERIOD = timedelta(days=7)
MIN_CALIBRATION_HOURS = 7 * 24
HOT_HOUR_C = 30.0  # Reference outdoor temperature on the ERCOT COP curve.
BOOTSTRAP_DRAWS = 10_000


@dataclass(frozen=True)
class CalibrationWeek:
    start: datetime
    calibration_hours: int
    test: NDArray[np.bool_]
    offsets_kw: FloatArray


def minute_readings(path: Path, columns: tuple[str, ...]) -> dict[datetime, FloatArray]:
    """Average valid records within each timestamped summer minute, separately by meter stream."""
    minutes: dict[datetime, list[tuple[float, ...]]] = {}
    with ZipFile(path) as archive:
        member, = (name for name in archive.namelist() if name.endswith(".csv") and "/" not in name)
        with archive.open(member) as raw, TextIOWrapper(raw, encoding="utf-8-sig", newline="") as handle:
            reader = csv.reader(handle)
            header = next(reader)
            timestamp = header.index("ts")
            indices = tuple(header.index(column) for column in columns)
            for row in reader:
                stamp = row[timestamp]
                month = MONTHS.get(stamp[4:7])
                if month is None or stamp[11:15] not in YEARS:
                    continue
                if stamp[25:33] != "GMT-0600":
                    raise ValueError(f"Expected Mountain Daylight Time for summer readings: {stamp}")
                values = tuple(row[index] for index in indices)
                if not all(values):
                    continue
                readings = tuple(float(value) for value in values)
                if not all(np.isfinite(readings)) or (len(columns) > 1 and min(readings) < 0):
                    continue
                minute = datetime(int(stamp[11:15]), month, int(stamp[8:10]),
                                  int(stamp[16:18]), int(stamp[19:21]))
                minutes.setdefault(minute, []).append(readings)
    return {minute: np.mean(values, axis=0) for minute, values in minutes.items()}


def load_hourly(archives: Path) -> tuple[list[datetime], FloatArray]:
    """Return hours and columns of IT kW, cooling-system kW, and outdoor °C."""
    for name, (_, digest) in ARCHIVES.items():
        with (archives / name).open("rb") as handle:
            if file_digest(handle, "sha256").hexdigest() != digest:
                raise ValueError(f"Archive differs from the published snapshot: {archives / name}")
    power = minute_readings(archives / "power.zip", ("it_power_kw", "cooling_kw", "hvac_kw", "pump_kw"))
    weather = minute_readings(archives / "outside.zip", ("outdoor_air_temp",))
    by_hour: dict[datetime, list[tuple[float, float, float]]] = {}
    for minute in sorted(power.keys() & weather.keys()):
        it_kw, *cooling_kw = power[minute]
        outdoor_f, = weather[minute]
        hour = minute.replace(minute=0)
        by_hour.setdefault(hour, []).append((it_kw, sum(cooling_kw), (outdoor_f - 32) * 5 / 9))
    hours = [hour for hour, rows in by_hour.items() if len(rows) >= MIN_PAIRED_MINUTES]
    return hours, np.array([np.mean(by_hour[hour], axis=0) for hour in hours])


def design_matrices(hourly: FloatArray) -> tuple[FloatArray, ...]:
    it_kw, _, ambient_c = hourly.T
    scenario = nominal_scenario()
    offset = ambient_c - scenario.settings.thermostat_c
    cop_constant = scenario.cop_at_ambient(np.array([30.0]))[0]
    cop_ambient = scenario.cop_at_ambient(ambient_c)
    intercept = np.ones_like(ambient_c)
    return (
        np.column_stack((intercept, it_kw)),
        np.column_stack((intercept, it_kw / cop_constant, offset / cop_constant)),
        np.column_stack((intercept, it_kw / cop_ambient, offset / cop_ambient)),
    )


def walk_forward_offsets(hours: list[datetime], frozen_error_kw: FloatArray) -> tuple[list[CalibrationWeek], FloatArray]:
    """Adjust only the intercept, using cooling observations strictly before the scoring week."""
    dates = np.array(hours, dtype="datetime64[h]")
    adjusted_error_kw = np.full_like(frozen_error_kw, np.nan)
    weeks = []
    week_count = (hours[-1] - FIRST_SCORING_WEEK) // SCORING_PERIOD + 1
    for index in range(week_count):
        start = FIRST_SCORING_WEEK + index * SCORING_PERIOD
        calibration = (dates >= np.datetime64(start - CALIBRATION_PERIOD)) & (dates < np.datetime64(start))
        test = (dates >= np.datetime64(start)) & (dates < np.datetime64(start + SCORING_PERIOD))
        count = int(calibration.sum())
        if count < MIN_CALIBRATION_HOURS or not test.any():
            continue
        offset = -np.median(frozen_error_kw[calibration], axis=0)
        adjusted_error_kw[test] = frozen_error_kw[test] + offset
        weeks.append(CalibrationWeek(start, count, test, offset))
    return weeks, adjusted_error_kw


def recalibration_summary(hours: list[datetime], measured_kw: FloatArray, outdoor_c: FloatArray,
                          predictions_kw: FloatArray) -> list[str]:
    frozen_error_kw = predictions_kw - measured_kw[:, None]
    weeks, adjusted_kw = walk_forward_offsets(hours, frozen_error_kw)
    if len(weeks) < 2:
        raise ValueError("The recalibration comparison requires at least two eligible scoring weeks.")
    scored = np.logical_or.reduce([week.test for week in weeks])
    if np.any(adjusted_kw[scored] + measured_kw[scored, None] < 0):
        raise ValueError("Recalibration produced negative cooling power.")

    lines = ["", "Weekly offset recalibration | 2025 | same scored hours in every comparison",
             "The original 2024 slopes stay fixed. Each Monday adds the median measured-minus-predicted",
             "residual from the previous 14 calendar days to the following week's frozen predictions.",
             f"Minimum calibration support: {MIN_CALIBRATION_HOURS} hours; hot hours: at least {HOT_HOUR_C:g} C.",
             f"{scored.sum():,} hours in {len(weeks)} weeks; first origin {weeks[0].start:%Y-%m-%d}.",
             "Offsets and errors in kW; positive bias indicates overprediction.",
             f"{'Week of':12s} {'Fit hours':>9s} {'Test hours':>10s} {'IT-only offset':>14s} "
             f"{'Constant COP':>13s} {'Outdoor COP':>12s}"]
    for week in weeks:
        it, constant, outdoor = week.offsets_kw
        lines.append(f"{week.start:%Y-%m-%d}   {week.calibration_hours:8d} {week.test.sum():10d} "
                     f"{it:14.2f} {constant:13.2f} {outdoor:12.2f}")

    draws = np.random.default_rng(SEED).integers(0, len(weeks), size=(BOOTSTRAP_DRAWS, len(weeks)))
    for label, included in (("All hours", scored), ("Hot hours", scored & (outdoor_c >= HOT_HOUR_C))):
        if not included.any():
            raise ValueError(f"No scoring hours in subset: {label}")
        lines.extend(("", f"{label} ({included.sum():,} h)",
                      f"{'Model':26s} {'Frozen MAE':>10s} {'Frozen bias':>11s} "
                      f"{'Adjusted MAE':>12s} {'Adjusted bias':>13s}"))
        frozen = frozen_error_kw[included]
        adjusted = adjusted_kw[included]
        for i, name in enumerate(MODELS):
            lines.append(f"{name:26s} {np.abs(frozen[:, i]).mean():10.2f} {frozen[:, i].mean():11.2f} "
                         f"{np.abs(adjusted[:, i]).mean():12.2f} {adjusted[:, i].mean():13.2f}")

        # Resample paired weeks and weight each included hour equally, even in weeks with missing readings.
        masks = [week.test & included for week in weeks]
        counts = np.array([mask.sum() for mask in masks])
        sample_counts = counts[draws].sum(axis=1)
        nonempty = sample_counts > 0
        lines.append(f"Paired adjusted MAE differences, 95% percentile intervals "
                     f"({BOOTSTRAP_DRAWS:,} week resamples, seed {SEED}; {np.count_nonzero(counts)} contributing weeks)")
        for candidate, reference in ((2, 0), (1, 0), (2, 1)):
            paired = np.abs(adjusted_kw[:, candidate]) - np.abs(adjusted_kw[:, reference])
            totals = np.array([paired[mask].sum() for mask in masks])
            samples = totals[draws[nonempty]].sum(axis=1) / sample_counts[nonempty]
            low, high = np.quantile(samples, (0.025, 0.975))
            lines.append(f"  {MODELS[candidate]} minus {MODELS[reference]}: "
                         f"{paired[included].mean():+.2f} kW [{low:+.2f}, {high:+.2f}]")
    return lines


def run_comparison(archives: Path, out: Path) -> str:
    hours, hourly = load_hourly(archives)
    fit = np.array([hour.year == 2024 for hour in hours])
    test = ~fit
    if not fit.any() or not test.any():
        raise ValueError("Both summers must contain matched hours.")
    it_kw, target, temperature = hourly.T
    predictions = []
    lines = ["NLR ESIF held-out cooling-system power check | Golden, Colorado | MDT"]
    for label, mask in (("Fit", fit), ("Holdout", test)):
        selected = [hour for hour, keep in zip(hours, mask, strict=True) if keep]
        lines.append(f"{label:7s} {len(selected):,}/2,208 hours on {len({t.date() for t in selected})} days, "
                     f"{selected[0]:%Y-%m-%d %H:%M} to {selected[-1]:%Y-%m-%d %H:%M}, "
                     f"outdoor {temperature[mask].min():.2f} to {temperature[mask].max():.2f} C, "
                     f"mean IT {it_kw[mask].mean():.2f} kW, "
                     f"mean cooling {target[mask].mean():.2f} kW")
    lines.extend(("", f"{'Model':26s} {'Fit MAE':>9s} {'Test MAE':>9s} {'Test RMSE':>10s} {'Test bias':>10s}"))
    coefficients = []
    for name, matrix in zip(MODELS, design_matrices(hourly), strict=True):
        parameters, _ = nnls(matrix[fit], target[fit])
        estimates = matrix @ parameters
        if not np.all(np.isfinite(estimates)) or np.any(estimates < 0):
            raise ValueError(f"Nonphysical cooling estimate from {name}.")
        error = estimates - target
        test_error = error[test]
        lines.append(f"{name:26s} {np.abs(error[fit]).mean():9.2f} {np.abs(test_error).mean():9.2f} "
                     f"{np.sqrt(np.square(test_error).mean()):10.2f} {test_error.mean():10.2f}")
        predictions.append(estimates[test])
        coefficients.append(f"{name}: " + ", ".join(f"{value:.6f}" for value in parameters))
    lines.extend(("", "Fitted coefficients in design-matrix order", *coefficients, "", "Holdout MAE by month (kW)"))
    test_months = np.array([hour.month for hour, keep in zip(hours, test, strict=True) if keep])
    for month in MONTHS.values():
        included = test_months == month
        if included.any():
            errors = [np.abs(prediction[included] - target[test][included]).mean() for prediction in predictions]
            lines.append(f"{datetime(2025, month, 1):%B} ({included.sum():,} h): "
                         + ", ".join(f"{error:.2f}" for error in errors))
    test_hours = [hour for hour, keep in zip(hours, test, strict=True) if keep]
    lines.extend(recalibration_summary(test_hours, target[test], temperature[test], np.column_stack(predictions)))
    report = "\n".join(lines) + "\n"
    out.mkdir(parents=True, exist_ok=True)
    (out / "cooling_validation_summary.txt").write_text(report, encoding="utf-8")
    save_cooling_validation_plot(out, temperature[test], target[test], dict(zip(MODELS, predictions, strict=True)))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, help="Use local power.zip and outside.zip instead of downloading.")
    args = parser.parse_args()
    if args.archives is not None:
        print(run_comparison(args.archives, Path("outputs")), end="")
        return
    with TemporaryDirectory(prefix="nlr-cooling-") as folder:
        archives = Path(folder)
        for name, (asset, _) in ARCHIVES.items():
            with urlopen(CATALOG + asset, timeout=90) as response, (archives / name).open("wb") as target:
                copyfileobj(response, target)
        print(run_comparison(archives, Path("outputs")), end="")


if __name__ == "__main__":
    main()
