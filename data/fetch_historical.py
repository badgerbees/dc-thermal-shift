"""Rebuild the frozen September 2026 ERCOT North / DFW validation inputs."""

import csv
import io
import json
import math
from bisect import bisect_right
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

UTC = timezone.utc
CDT = timezone(timedelta(hours=-5))  # Every date in this September window is on CDT.
START = datetime(2026, 9, 1, tzinfo=CDT).astimezone(UTC)
STOP = datetime(2026, 10, 1, tzinfo=CDT).astimezone(UTC)
HOUR = timedelta(hours=1)
MAX_WEATHER_AGE = timedelta(minutes=90)  # Permit carrying a single missing routine observation.
PRICE_URL = "https://api.dryos.ai/v1/datasets/ercot-dam-spp/query"
WEATHER_URL = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
OUTPUT = Path(__file__).with_name("ercot_north_dfw_2026_09.csv")
FIELDS = ("hour_start_cdt", "price_usd_per_mwh", "price_published_utc", "ambient_c", "weather_observed_utc")
UNAVAILABLE_DATES = {f"2026-09-{day:02d}" for day in range(23, 28)}


def fetch(url: str, params: dict[str, str | int]) -> str:
    with urlopen(f"{url}?{urlencode(params)}", timeout=45) as response:
        return response.read().decode("utf-8-sig")


def load_prices() -> dict[datetime, tuple[float, datetime]]:
    prices = {}
    start = START
    while start < STOP:
        end = min(start + timedelta(days=7), STOP)
        result = json.loads(fetch(PRICE_URL, {
            "node": "LZ_NORTH", "start": start.isoformat(), "end": end.isoformat(), "limit": 600,
        }))
        if result["dataset"] != "ercot-dam-spp":
            raise ValueError("Unexpected price dataset.")
        for row in result["rows"]:
            hour = datetime.fromisoformat(row["interval_start_utc"])
            published = datetime.fromisoformat(row["source_published_at_utc"])
            price = float(row["spp"])
            if (row["iso"], row["market"], row["node"]) != ("ERCOT", "DAM", "LZ_NORTH"):
                raise ValueError(f"Unexpected settlement point or market at {hour}.")
            if not start <= hour < end or hour in prices or published >= hour or not math.isfinite(price):
                raise ValueError(f"Invalid price, duplicate, or publication time at {hour}.")
            prices[hour] = price, published
        start = end
    return prices


def load_weather() -> dict[datetime, float]:
    response = fetch(WEATHER_URL, {
        "station": "DFW", "data": "tmpc", "year1": 2026, "month1": 9, "day1": 1,
        "year2": 2026, "month2": 10, "day2": 2, "tz": "Etc/UTC", "format": "onlycomma",
        "latlon": "no", "elev": "no", "missing": "empty", "trace": "empty", "report_type": 3,
    })
    readings: dict[datetime, float] = {}
    for row in csv.DictReader(io.StringIO(response)):
        if row["station"] != "DFW":
            raise ValueError("Unexpected station in airport observations.")
        if not row["tmpc"]:
            continue
        stamp = datetime.fromisoformat(row["valid"]).replace(tzinfo=UTC)
        value = float(row["tmpc"])
        if not math.isfinite(value) or (stamp in readings and readings[stamp] != value):
            raise ValueError(f"Invalid or conflicting airport temperatures at {stamp}.")
        readings[stamp] = value
    return readings


def main() -> None:
    prices, observations = load_prices(), load_weather()
    observed_at = sorted(observations)
    all_hours = [START + i * HOUR for i in range(int((STOP - START) / HOUR))]
    hours = [hour for hour in all_hours if hour.astimezone(CDT).date().isoformat() not in UNAVAILABLE_DATES]
    if set(hours) != set(prices):
        raise ValueError("Archive coverage differs from the frozen snapshot. Review the source before replacing it.")
    rows = []
    for hour in hours:
        i = bisect_right(observed_at, hour) - 1
        if i < 0 or hour - observed_at[i] > MAX_WEATHER_AGE:
            raise ValueError(f"No routine airport reading within 90 minutes at {hour}.")
        stamp = observed_at[i]
        price, published = prices[hour]
        rows.append((hour.astimezone(CDT).isoformat(), f"{price:.2f}", published.isoformat(),
                     f"{observations[stamp]:.2f}", stamp.isoformat()))
    with OUTPUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(FIELDS)
        writer.writerows(rows)
    print(f"Wrote {len(rows)} matched hourly records to {OUTPUT}.")
    print("Archive dates without prices: " + ", ".join(sorted(UNAVAILABLE_DATES)) + ".")


if __name__ == "__main__":
    main()
