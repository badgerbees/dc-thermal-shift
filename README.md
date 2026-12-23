# dc-thermal-shift

[Submission paper (PDF)](paper/main.pdf) · [Download the model source](https://github.com/badgerbees/dc-thermal-shift/archive/refs/heads/main.zip)

## Run the model

Extract the source download and open a terminal in the folder containing `main.py`. Use Python 3.11.

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
```

**macOS or Linux**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python main.py
```

After dependencies are installed, the main run needs no network connection. Look for **20.15% cost savings and 1.54 MW peak reduction** against FCFS in the output. The run also prints validation and sensitivity checks and saves five figures as PNGs and PDFs. [Reference output](outputs/ercot_summary.txt)

The reference run used **CPython 3.11.0, NumPy 2.4.6, SciPy 1.17.1, bundled HiGHS 1.12.0, and Matplotlib 3.10.8**. The Monte Carlo seed is `20261222` and the MPC seed is `20261223`.

## Study overview

Can a Dallas–Fort Worth data center save money by shifting batch compute and pre-cooling ahead of high ERCOT North day-ahead prices? Interactive traffic stays online around the clock. A 24-hour linear program moves only flexible batch jobs and shares the three baselines' 27°C ceiling. On the synthetic summer peak day, Optimized saves **20.15%** against FCFS and reduces peak draw by **1.54 MW**. Across 25 complete September 2026 days with actual prices and weather, median modeled savings are **13.95% vs. FCFS**, **9.47% vs. StaticCoolingLP**, and **1.77% vs. a matched fixed-thermostat LP**. A controller that replans hourly using the remaining day-ahead prices and current outdoor temperature saves a median **8.97%** versus StaticCoolingLP and finishes a median **0.79%** above the hindsight optimum.

Run `.\.venv\Scripts\python.exe historical.py` for the historical replay. The script reads a frozen CSV, requires no network connection, and writes [`historical_summary.txt`](outputs/historical_summary.txt), [`historical_daily.csv`](outputs/historical_daily.csv), and the sixth figure as PNG and PDF. The [data notes](data/README.md) specify the archive sources, joins and missing dates.

## Four strategies

| Strategy | Planning and evaluation |
| --- | --- |
| **FCFS** | Fills the available batch pool as soon as jobs arrive in queue order. Holds the indoor thermostat at 27°C. |
| **Flat** | Spreads each job evenly through its own arrival-to-deadline window. Holds 27°C. |
| **StaticCoolingLP** | Minimizes day-ahead energy costs using cooling equal to 30% of IT draw in the planning model. Replays the chosen batch schedule with the physical RC model, ambient-dependent COP and 27°C thermostat for evaluation. |
| **Optimized** | Chooses batch dispatch and thermal removal together. Minimizes day-ahead energy costs, the daily peak proxy and batch switching cost. |

All strategies use the same hourly conditions, workload, physical constraints and scoring. The same initial and final temperature prevents borrowing cooling from the next day. Each physical schedule is checked separately from the planner.

### Historical controls and available information

The historical replay changes only outdoor temperatures and day-ahead prices. The full-day Optimized and ThermostatLP schedules both use observed full-day weather and the same energy, peak and switching objective. ThermostatLP holds 27°C, so the cost difference isolates the opportunity from shifting cooling under these assumptions. An energy-only rerun sets both penalty weights to zero for both policies and still gives **1.87%** median savings from cooling flexibility. The full strategy gap versus StaticCoolingLP also reflects its energy-only planning objective and its static cooling approximation.

DayAheadThermostat plans each day using the known prices and a constant weather forecast equal to the midnight airport temperature. It executes those batch decisions with the actual hourly thermostat response and saves a median 6.95% against StaticCoolingLP. The four-hour MPC uses the latest available reading as the temperature forecast for the remaining slots in each four-hour window. It beats StaticCoolingLP on 17 of 25 dates and costs more than DayAheadThermostat on all 25. RecedingDayLP uses the same persistence forecast but optimizes through midnight, when it returns to 27°C. It beats the four-hour MPC by a median 7.99% and DayAheadThermostat by 1.78%. This comparison changes both the forecast horizon and the terminal constraint. None of these controllers uses future measured temperatures to make a decision. Full-day Optimized uses the observed trace as a hindsight benchmark.

Run `.\.venv\Scripts\python.exe deployment.py` to compare RecedingDayLP against the same hourly planner locked at 27°C. The script replays both policies under five peak and switching cost assumptions and writes [`deployment_summary.txt`](outputs/deployment_summary.txt) and [`deployment_daily.csv`](outputs/deployment_daily.csv). Flexible cooling saves a median $115.23 per day under nominal weights. A constant overhead of $124.70 per replayed day offsets the sample's mean gains, or $110.98 under energy-only scoring. At a hypothetical $100/day overhead, net savings are positive on 18 of 25 days. These are modeled decision thresholds for the sample. They do not estimate equipment cost or annual bill savings.

### Held-out cooling measurements

The independent cooling-power check uses public measurements from the Energy Systems Integration Facility in Golden, Colorado. It fits hourly IT and weather inputs to measured cooling-system electricity in summer 2024 and scores on 1,990 held-out hours in summer 2025. The IT-only baseline had 65.21 kW mean absolute error. The steady-state RC approximation had 64.68 kW error with constant COP and 65.74 kW with the ERCOT outdoor COP correction. All three overpredicted cooling power by about 65 kW on average. The result supports site calibration before operating decisions. The ERCOT bill and pre-cooling benefits remain modeled estimates. [NLR dataset](https://doi.org/10.7799/3015212)

Weekly offsets fitted on the previous 14 days cut MAE by about 73% for all three models on the same 1,630 scoring hours. After recalibration, MAE was 17.79 kW for IT-only, 17.46 kW for constant COP, and 17.53 kW for outdoor COP. The paired outdoor-COP minus IT-only MAE difference was −0.25 kW (95% week-bootstrap interval −1.35 to 0.94 kW). On 267 hours at or above 30°C it was −2.37 kW (−9.26 to 4.69 kW). This supports routine local recalibration. The extra prediction value of the outdoor COP correction remains uncertain.

Run `.\.venv\Scripts\python.exe cooling_validation.py` to fetch the public archives and reproduce the [summary](outputs/cooling_validation_summary.txt) and [vector figure](outputs/07_cooling_validation.pdf). See the [data notes](data/README.md) for the exact inputs and offline command.

## Formulation

Hours use Central Daylight Time (CDT, UTC−5). The solver can divide any job's compute across the allowed hours. Its idle-power model charges the always-on fleet once and adds power in proportion to utilization. The RC model determines how much heat accumulates as outdoor heat leaks in, IT generates heat, and the CRAC removes it. During expensive hours the optimizer can draw on cooling stored in the building mass.

| Symbol | Unit | Meaning |
| --- | --- | --- |
| $t,\Delta t,a_j,d_j$ | h | Hour index, 1 h step, arrival and exclusive deadline |
| $x_{j,t}, X_t$ | MW | Incremental batch IT power by job, with $X_t=\sum_j x_{j,t}$ |
| $E_j$ | MWh | Job demand expressed as incremental IT energy |
| $P_{\max}, I_t$ | MW | Fleet peak IT power and total IT draw |
| $c,u_{f,t},u_t,f_{\mathrm{par}}$ | fraction | Fleet idle fraction, fixed utilization, total utilization and parasitic overhead |
| $A_t,T_t,T_{\mathrm{sup}}$ | °C | Outdoor air, modeled server inlet, CRAC supply air |
| $C_{\mathrm{th}},R_{\mathrm{th}}$ | MWhₜₕ/°C, °C/MWₜₕ | Effective thermal mass and envelope resistance |
| $Q_t$ | MWₜₕ | CRAC thermal removal |
| $\mathrm{COP}_t,d$ | dimensionless | Effective cooling COP and fractional degradation |
| $G_t,P$ | MW | Grid draw and peak demand epigraph |
| $s_t$ | MW | Absolute batch ramp epigraph |
| $p_t,\lambda,w$ | USD/MWh, USD/MW-day, USD/MW of change | Hourly day-ahead energy price, daily demand-cost proxy and switching weight |

Job energy conservation and the IT model are

$$
x_{j,t}\ge0,\qquad x_{j,t}=0\text{ outside }[a_j,d_j),\qquad
\Delta t\sum_{t=a_j}^{d_j-1}x_{j,t}=E_j,
$$

$$
u_t=u_{f,t}+\frac{X_t}{P_{\max}(1-c)},\qquad
I_t=P_{\max}[c+(1-c)u_t],\qquad u_t\le1,\quad X_t\le X_{\max}.
$$

Constant inputs within an hour give the exact RC step

$$
\alpha=1-e^{-\Delta t/(R_{\mathrm{th}}C_{\mathrm{th}})},\qquad
T_{t+1}=T_t+\alpha(A_t-T_t)+\alpha R_{\mathrm{th}}(I_t-Q_t).
$$

Within an hour the single temperature state is monotone, so the endpoint bounds also bound it between samples. The model uses Li et al.'s supply-air curve and a separate assumed heat-rejection correction for outdoor temperature. The supply setting is exogenous, so COP is known per hour and the electrical balance stays linear.

$$
\mathrm{COP}_{\mathrm{sup}}(T_{\mathrm{sup}})=0.0068T_{\mathrm{sup}}^2+0.0008T_{\mathrm{sup}}+0.458,
$$

$$
\mathrm{COP}_t=\mathrm{COP}_{\mathrm{sup}}\,\mathrm{clip}[1-0.025(A_t-30),0.55,1.15](1-d),\qquad
G_t=(1+f_{\mathrm{par}})I_t+\frac{Q_t}{\mathrm{COP}_t}.
$$

The objective is in USD for one day. Each hourly grid-energy quantity in MWh is multiplied by its day-ahead price in USD/MWh. Batch switching penalizes the absolute change in aggregate batch power as a proxy for cycling and migration overhead. It starts from $X_{-1}=0$. The grid slew constraint applies between adjacent in-day slots.

$$
\min\ \Delta t\sum_t p_tG_t+\lambda P+w\sum_t s_t,\qquad
P\ge G_t,\qquad s_t\ge X_t-X_{t-1},\qquad s_t\ge X_{t-1}-X_t.
$$

The physical bounds are $22\le T_t\le27$ with $T_0=T_{24}=27$, $0\le Q_t\le Q_{\max}$, $0\le G_t\le G_{\max}$ and $|G_t-G_{t-1}|\le S\Delta t$ for $t\ge1$. Hourly PUE is $G_t/I_t$. Daily PUE is total grid energy divided by total IT energy. The one-day objective assumes exposure to the modeled hourly day-ahead prices. It omits hedges, retail fees, real-time settlement, and delivery tariffs based on monthly 15-minute demand or coincident peaks. Plant simplifications include a single temperature state and fixed CRAC supply air, with no explicit humidity, rack-to-rack gradients or chiller staging.

## Nominal inputs

| Input | Value and basis |
| --- | --- |
| ERCOT day-ahead energy prices | Synthetic `LZ_NORTH` settlement point price curve in `config.py`, with $18–$28/MWh overnight lows representing a wind-assisted scenario and $110–$229/MWh from 14:00 to 19:00 CDT (end exclusive). The reporting window has a mean price of $166/MWh and the other hours average $42.32/MWh. ERCOT uses settlement point prices for its load zones. [ERCOT market prices](https://www.ercot.com/mktinfo/prices), [historical DAM load-zone prices](https://www.ercot.com/mp/data-products/data-product-details?id=np4-180-er) |
| Market context | EIA reports approximately 91.1 GW of ERCOT system hourly demand on July 22, 2026. IEEFA reports 91,089 MW on July 22 and a $229/MWh summer day-ahead high. The case uses the latter as the synthetic curve's upper anchor. The hourly curve is an illustrative market scenario rather than a reconstruction of that delivery date or a measured North-zone maximum. [EIA record-day report](https://www.eia.gov/todayinenergy/detail.php?id=67906), [IEEFA summer review](https://ieefa.org/resources/despite-record-summer-demand-solar-storage-kept-ercot-prices-low) |
| Modeled penalties | $300/MW-day of maximum site draw, equivalent to $9/kW-month on a 30-day scaling basis, and $5/MW of absolute batch change. These are study parameters. Oncor's nonresidential kW-demand charges motivate the demand term. PJM's 2026/27 $329.17 per unforced MW-day capacity clearing price gives a separate US market benchmark for scale. [Oncor delivery charges](https://www.oncor.com/content/oncorwww/us/en/home/about-us/regulatory/delivery-charges-101.html), [PJM auction report, Table 1](https://www.pjm.com/-/media/DotCom/markets-ops/rpm/rpm-auction-info/2026-2027/2026-2027-bra-report.pdf) |
| Outdoor profile | Synthetic 24–38°C hot DFW day. The airport's 1991–2020 July normal daily low and high are 24.3°C and 35.3°C, so the case represents a hotter-than-normal afternoon. [NOAA DFW airport climate normals](https://www.ncei.noaa.gov/access/services/data/v1?dataset=normals-monthly-1991-2020&stations=USW00003927&format=pdf) |
| Indoor and supply temperature | 22°C operating floor, 27°C initial, terminal and upper temperatures. 21°C exogenous CRAC supply. The upper temperature is the ASHRAE recommended bound for classes A1–A4. [ASHRAE thermal guidelines, Table 2.1](https://ashrae.org/file%20library/technical%20resources/bookstore/supplemental%20files/therm-gdlns-5th-r-e-refcard.pdf#page=1) |
| Envelope and plant | $C_{\mathrm{th}}=1.8$ MWhₜₕ/°C and $R_{\mathrm{th}}=9$ °C/MWₜₕ. Cooling capacity 8.5 MWₜₕ. Parasitics 8% of IT draw, dissipated outside the modeled zone. Outdoor COP correction and degradation ranges are illustrative. |
| Fleet and workloads | 6.9 MW nameplate at full utilization and $c=0.28$. The fixed utilization profile gives 2.88–3.36 MW fixed IT draw. Seven jobs require 22.6 MWh in total and share a 3.0 MW batch pool. See `config.py` for job windows. |
| Substation | 10.5 MW hard limit with 5.0 MW/h in-day slew. These illustrative limits keep immediate FCFS dispatch feasible under the hotter DFW profile and seeded uncertainty trials. |

## Validation and interpretation

- The thermal-cap relaxation removes only the interior upper bounds. It retains the terminal state, lower temperature bound and all other constraints, so its objective is a lower bound. The printed gap divides the cost difference by the constrained optimum. The relaxed schedule can exceed 27°C and serves only as a mathematical bound.
- Shadow prices are positive marginal cost relief from raising a bound. The thermal values are per hourly state. Their sum gives the local value of relaxing every interior bound together. Finite differences confirm that sum and the grid cap derivative in a separate binding feeder case. The nominal feeder has headroom.
- Flat tariff alone leaves several scheduling incentives intact. For the COP-only check, both strategies hold 27°C and peak and switching weights are zero. At constant COP, shifting energy cannot change cost in that controlled case because the envelope heat load and total IT energy are unchanged. The full flat-tariff run is reported separately.
- Zero batch gives identical cost with the common thermostat. The unrestricted optimizer can still shift cooling under the nominal hourly day-ahead prices. A second zero-batch case with constant ambient, fixed load and price checks equality for the unrestricted optimizer at thermal equilibrium.
- The three-hour test uses a 1 MW batch pool, 1 MW fixed IT and two 1 MWh jobs. Each has a different $30/MWh hour available and both can use the $60/MWh middle hour. Dispatching them in the cheap hours is the unique minimum. Cooling COP is normalized to 3 for hand arithmetic, giving 5 MWh IT + 5/3 MWh cooling = 20/3 MWh grid energy and $240 in energy costs.
- The nominal temperature touches 27°C at the first internal hour. The hot-side stress test scans uniform outdoor shifts in 1°C steps and bisects the first feasible/infeasible bracket to within 0.005°C. The boundary near a 71.4°C outdoor daily maximum is an extrapolated model stress test. The relaxed solve at that point confirms that the interior ceiling drives the loss of feasibility.

## Sensitivity and forecast uncertainty

- **Heatwaves and Monte Carlo.** Heatwaves add +1, +2 or +3°C across the day. The 500 Monte Carlo pairs jitter the daily mean outdoors by ±1.5°C, add a sinusoid with amplitude from 0 to 0.6°C and random phase, vary COP degradation from 0 to 15%, and vary flexible share by ±3.5 percentage points. All draws are uniform. Both policies in a pair receive the same inputs. Workload scaling preserves total daily IT energy and the fleet idle floor.
- **Flexibility and prices.** The 0–50% sweep preserves total IT energy and the job windows. The largest sampled saving occurs at 25% flexible share. The price sweep scales the 14:00–19:00 slots proportionally while keeping off-peak prices and within-window price shape fixed. Its ratio is the mean peak-window price divided by the mean price outside the window. A ratio of 1 equalizes these two means, while the separate flat-price check replaces every hourly price with the same day mean. Fixed-plan savings in USD are affine in the ratio. Positive endpoint savings certify that re-optimization saves throughout 1.00–7.00. The fixed nominal plan crosses zero near 0.139, where the former peak hours have a lower mean price than the other hours.
- **Thermal mass and switching.** Cooling stored at the peak-price window's start is $C_{\mathrm{th}}(27-T_{14})$. The Pareto plot compares energy-plus-peak cost and total batch ramp $\sum_t |X_t-X_{t-1}|$ while varying $w$. The plotted cost excludes the varying switching penalty, so the coordinates represent the same two quantities throughout the sweep.
- **Rolling MPC.** The controller sees the current measured ambient and a forecast for the next three hours. At lead $k$ the synthetic error is uniform on $[-\eta k,+\eta k]$ in °C. One action is applied per solve, with temperature, previous draws, peak-to-date and job energy carried forward. Beyond the four physical slots, a batch-only feasibility tail reserves shared capacity before deadlines without pricing future actions or using future weather. Each physical window ends at 27°C. Job windows and fixed IT are assumed known. The five noise levels use the same 16 draws per level, with zero noise solved once. Median and IQR use realized costs. The zero-noise MPC gap includes the finite window and thermostat terminal rule, while changes across noise levels capture forecast error in this setup.

## References and AI disclosure

- Li et al. supply the affine server power law and CRAC COP polynomial, equations (3) and (5). [Energies 2019](https://doi.org/10.3390/en12081494)
- Rostami, Down and Karakostas motivate the absolute workload switching penalty and receding-horizon MPC. The project applies them to aggregate batch power and ambient forecasts. [arXiv:2308.12559](https://arxiv.org/abs/2308.12559)
- Liu et al. motivate integrating dynamic electricity prices, workload planning and variable cooling efficiency. The 30%-of-IT proxy is the benchmark assumption used in this project. [SIGMETRICS 2012](https://doi.org/10.1145/2318857.2254779)

**AI-use disclosure.** OpenAI Codex assisted with repository setup, model formulation, code, figures, and drafting and editing the manuscript and documentation. Verification included a hand-calculated three-hour case, numerical checks of feasibility and shadow prices, and comparisons of reported results with the saved solver and validation outputs.
