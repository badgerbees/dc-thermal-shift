# Observed-input replay snapshot

`ercot_north_dfw_2026_09.csv` contains 600 hourly records on the 25 complete delivery dates in the September 2026 calendar window. The selected window was the first full calendar month after the start of available Dryos coverage. The archive returned no prices for September 23–27. All available complete dates were included. No prices were filled or substituted. The workload, facility parameters and bill model used with this file are the synthetic defaults in `config.py`.

| Field | Definition |
| --- | --- |
| `hour_start_cdt` | Start of the operating hour, at UTC−05:00. Every included date has exactly 24 hourly rows. |
| `price_usd_per_mwh` | `LZ_NORTH` ERCOT day-ahead settlement point price for that hour. |
| `price_published_utc` | Source publication time supplied by the price archive. Every observation was published before midnight CDT starting its delivery day. |
| `ambient_c` | Latest routine DFW Airport ASOS temperature at or before the start of the operating hour, in °C. |
| `weather_observed_utc` | UTC timestamp of the airport reading. The usual lag is seven minutes. Two slots carry a single missing report, using the previous reading from 67 minutes earlier. |

Prices were read from the [Dryos ERCOT DAM SPP stream](https://www.dryos.ai/data/ercot/dam-spp), which archives the public [ERCOT NP4-190-CD report](https://www.ercot.com/mp/data-products/data-product-details?id=NP4-190-CD). Weather comes from the [Iowa Environmental Mesonet ASOS archive](https://mesonet.agron.iastate.edu/request/download.phtml), station `DFW`, routine report type `3`, in UTC. The prices are wholesale settlement point prices, and the airport temperatures are site weather proxies.

Run `python historical.py` from the repository root to reproduce the published replay from the frozen CSV without network access. Run `python data/fetch_historical.py` to rebuild the CSV from public endpoints. The fetcher rejects changed price coverage instead of silently substituting a different sample. Both scripts reject duplicate or invalid input. No date was removed based on its modeled cost or weather.

## NLR measured cooling-power check

The independent check uses the public Energy Systems Integration Facility HPC data in Golden, Colorado. It takes the two zipped CSV releases from the [NLR Data Catalog](https://doi.org/10.7799/3015212). Clark and Strelka describe the separately recorded IT, outdoor cooling, HVAC, pump and weather channels. Data credit goes to the U.S. Department of Energy, the National Renewable Energy Laboratory (now National Laboratory of the Rockies), and Alliance for Sustainable Energy, LLC. [Dataset license](https://data.nlr.gov/node/300/license)

| Field | How it is used |
| --- | --- |
| `ts` | Join the streams by recorded Mountain Daylight Time minute. Duplicate minute readings within a stream are averaged. |
| `it_power_kw` | Observed IT draw in kW. |
| `cooling_kw`, `hvac_kw`, `pump_kw` | Sum to the cooling-system electrical target in kW. Lighting and plugs are excluded. The archive already attributes 2.67 kW for the filter pump to `cooling_kw`, so the analysis adds no separate pump adjustment. |
| `outdoor_air_temp` | CSV weather temperature in °F, converted to °C. |

Only finite records with all required fields are used. Power records must also have nonnegative readings in every selected channel. Each hour averages the same matched minutes across power and weather, with at least 45 distinct paired minutes required. No values are imputed. The fit uses June through August 2024 and the test uses June through August 2025. All eligible hours in each window are included.

The weekly recalibration reuses the same 2024 fits. Starting Monday, June 16, 2025, each model adds the median measured-minus-predicted cooling residual from the preceding 14 calendar days to its frozen predictions for the next Monday-to-Monday block. An origin needs at least 168 matched calibration hours and one matched scoring hour. The models share the same calibration and scoring hours. The original frozen predictions are scored again on exactly the same hours as the adjusted predictions. All predictions condition on contemporaneous measured IT and weather. The hot-hour comparison uses outdoor temperatures of at least 30°C, the COP curve's reference temperature. Paired 95% percentile intervals resample intact scoring weeks 10,000 times with seed `20261222`, weighting sampled hours equally within each draw.

Run `python cooling_validation.py` from the repository root. It downloads the pinned archives to a temporary directory and verifies their SHA-256 hashes. To reuse local downloads, supply `--archives PATH` with the [power archive](https://data.nlr.gov/system/files/300/1757105566-esif.influx.buildingData.PUE.combined.csv.zip) saved as `power.zip` and the [weather archive](https://data.nlr.gov/system/files/300/1757105566-esif.influx.buildingData.outside.combined.csv.zip) saved as `outside.zip`. The original archives are about 156 MB combined. The script writes the fits, frozen holdout errors, weekly offsets and paired comparisons to `outputs/cooling_validation_summary.txt` and saves the frozen-holdout figure 07. It uses the same dependencies as the ERCOT model.
