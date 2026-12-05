# reGPU: Idle-GPU Compute Router — Solution & Data (Stockholm Fixathon)

Dec 4, 2026 · @Daniel

## Concept

We route flexible compute jobs to GPUs that already exist and sit idle, at the place and hour where electricity is cleanest and cheapest, while spreading wear so no card is used up early. Fewer new GPUs and less RAM need to be manufactured.

**Pitch:** Most privately owned GPUs sit idle most of the time, while the market pays more each month for old ones. We run every job where the power is clean and cheap and the hardware has life to spare, so fewer new GPUs need to be built.

- **Core trade-off:** a newer card needs less energy for the same work, but an older card in a zone where electricity is much cheaper at that moment can still be the cheaper choice. The engine compares every card at its own zone's price, slot by slot, and fills the cheapest option first (electricity, carbon, wear). At system level, using existing cards before buying new ones saves the most on clean grids, where manufacturing is a large share of a GPU's lifetime CO₂; the purchases avoided are reported as GPUs not bought.
- **One currency:** every placement gets one cost in € = electricity (spot plus fees) + carbon price × CO₂ + expected wear-and-failure cost. Purchase price and manufacturing CO₂ of owned cards are sunk; they enter only the capacity impact (GPUs not bought × manufacturing CO₂).
- **Who it's for:** any organization whose GPUs sit idle part of the time, from enterprises with in-house clusters to universities, research labs and smaller companies with their own rigs. Telemetry and surveys point to enterprise fleets as a large idle pool (see Context data). The engine works two ways: inside one owner's multi-site fleet, or as a neutral pool across owners, which no single owner can build alone. Home gaming PCs are a later step.
- **Pricing:** the scheduler minimizes total cost per job; who gets the savings is a separate pricing layer on top. A provider margin setting splits savings between lower customer prices and higher provider profit. A higher margin means fewer bookings and more idle hardware, so the setting affects how much idle hardware gets used, but not the CO₂ saved per job. In the demo it is one slider; no marketplace economics are built, since an energy track is judged on energy, CO₂ and hardware saved.
- **Track fit:** we submit to Track 2A (ABB, Reinvent Industrial Processes). The industrial process is operating a GPU fleet; the decision is where and when each job runs; the impact is less energy cost, fewer emissions and fewer new GPUs manufactured. Rebase's Grid API stays the main data source.
- **Prior art:** idle-GPU marketplaces (Vast.ai, Salad, Akash, io.net) compete on price; carbon-aware schedulers (Google, Electricity Maps, WattTime) ignore hardware. Our difference: lifecycle carbon (manufacturing + electricity) plus wear.

**How we meet the Track 2A criteria**

| ABB criterion | Our answer |
| --- | --- |
| Real industrial sustainability problem | GPU fleets sit idle most of the time while new GPUs keep being built; on clean grids, making a GPU is about 40% of its lifetime CO₂ |
| Data supports or automates a decision | Real prices, generation mix and job traces drive where and when each job runs |
| Clear link to less energy, materials, waste or emissions | Lower electricity cost and CO₂ per job; wear-aware routing extends card life, so fewer replacements are manufactured |
| Applicable in a real industrial setting | Any organization with idle GPUs, from enterprises with in-house clusters to universities and labs; runs inside one owner's multi-site fleet or as a pool across owners; plugs into existing job schedulers |

## Solution architecture

The prototype is a pipeline: five data feeds go into two predictors, a cost engine prices every possible placement, and an optimizer picks the cheapest one per job.

&#91;embedded content: prototype architecture · data → predictors → cost engine → optimizer → outputs\]

Only the forecaster is real ML on real data. The wear model is a labelled simulation, and the optimizer is classic optimization.

**Demo screens**

1. **Map:** Nordic and nearby zones colored by current price and carbon, with GPU sites as dots and jobs flowing between them.
2. **Timeline:** each GPU as a row, jobs as bars placed in cheap, clean hours; worn cards visibly get less work.
3. **Savings panel:** € saved, tonnes CO₂ avoided and "new GPUs not bought" versus the operational baseline (every job runs now on its owner's own GPUs) and the capacity baseline (each owner buys for its own deadlines).
4. **Cross-zone replay:** an old card in a cheap zone against a new card in an expensive zone, replayed over a real day of Rebase prices. Watch the winner switch when the price gap opens, with each card's cost split into electricity, carbon and wear. This is the money shot.
5. **Explain panel:** click any job and the LLM explains its placement in one sentence.

## Cost model

Each placement of a job (card type, server, site, start slot) gets one score in €: electricity (spot price plus fees), a fetched carbon price times CO₂, and an expected wear-and-failure cost. The optimizer fills the cheapest feasible options first under hard deadlines, like a merit order for compute. New GPUs avoided are reported separately as the capacity impact.

```latex
\begin{aligned}
D_{j,g} &= \frac{W_j}{\text{speed}_g(\text{class}_j)} && \text{h; } W_j \text{ in H100-equivalent hours} \\
F_n &= P^{\text{host,idle}}_n + N_n\,P^{\text{idle}}_g && \text{kW; wake-up power of server } n \\
\Delta P_j &= k_j\big(P^{\text{act}}_g - P^{\text{idle}}_g\big) + \tfrac{k_j}{N_n}\big(P^{\text{host,act}}_n - P^{\text{host,idle}}_n\big) + \mathbf{1}[\text{server off}]\,\tfrac{F_n}{m_n} && \text{kW} \\
\text{PUE}_s(\theta) &= \begin{cases} \text{PUE}^{\text{free}}_s & \theta < 8^\circ\text{C} \\ \text{PUE}^{\text{free}}_s + \frac{\theta-8}{10}\big(\text{PUE}^{\text{mech}}_s - \text{PUE}^{\text{free}}_s\big) & 8 \le \theta \le 18^\circ\text{C} \\ \text{PUE}^{\text{mech}}_s & \theta > 18^\circ\text{C} \end{cases} \\
E_t &= \Delta P_j \cdot \text{PUE}_s\big(\theta^{\text{out}}_s(t)\big) \cdot \Delta t_t && \text{kWh; } \Delta t = 0.25\text{ h, last slot partial} \\
\text{AF}(\theta) &= \exp\Big[\tfrac{E_a}{k_B}\Big(\tfrac{1}{\theta_{\text{ref}}} - \tfrac{1}{\theta}\Big)\Big] && \theta \text{ in kelvin} \\
\Delta H_c &= \Big(\tfrac{a_c + \sum_t \text{AF}(\theta^{\text{gpu}}_c)\,\Delta t_t}{\eta_g}\Big)^{\beta_g} - \Big(\tfrac{a_c}{\eta_g}\Big)^{\beta_g} && \text{Weibull, } \beta_g > 1 \\
\text{wear}_j &= \sum_{c \in \text{cards}(j)} \Delta H_c \Big(V_c + C^{\text{restart}}_j + \rho\,\lambda\,\tfrac{\text{EC}_g}{1000}\Big) + n^{\text{starts}}_j\,C^{\text{cycle}} && \text{EUR} \\
J_j &= \sum_t E_t\Big(\tfrac{\text{spot}_s(t) + \text{adder}_s}{1000} + \lambda\,\text{CI}_s(t)\cdot 10^{-6}\Big) + \text{wear}_j + C^{\text{move}}\,\mathbf{1}[s \neq \text{home}_j] + n^{\text{pause}}_j\,C^{\text{ckpt}} && \text{EUR}
\end{aligned}
```

**Units:** spot and adder in €/MWh, CI in gCO₂e/kWh, λ in €/tCO₂, EC in kgCO₂e, ages a and η in full-load-equivalent hours. The divisions by 1000 and 10⁶ are the conversions; leaving them out gives 1000× errors.

**Capacity impact (reported, not optimized):** GPUs not bought = new GPUs the owners would need to meet all deadlines on their own hardware (no pooling, no time shifting) minus new GPUs needed with pooling and shifting, both found by running the scheduler. Manufacturing CO₂ avoided = GPUs not bought × EC of a new card. This is where the "making a GPU is \~40% of its lifetime CO₂ in Sweden" argument enters.

- **Two levels:** the score J chooses among cards that already exist, so their purchase price and manufacturing CO₂ are sunk and stay out ([The Sunk Carbon Fallacy](https://arxiv.org/html/2410.15087v1)). Purchases only appear in the capacity impact.
- **Work is normalized:** each trace job's runtime is converted to H100-equivalent hours using the GPU type it ran on. Speed depends on job class: training follows FLOP/s at a precision the card supports; LLM inference follows memory bandwidth.
- **Server power is split into idle and active:** on a server that is on anyway, a job pays only its extra power; the first job on a sleeping server pays the wake-up power F (shared by the m jobs on it). This is what makes packing jobs pay off.
- **Prices:** published day-ahead prices (15-minute resolution from Rebase, known up to about a day ahead) plus a fixed per-site adder for grid fees and taxes. Price forecasts are only needed beyond the published horizon.
- **Carbon:** CI from Rebase generation mix × IPCC lifecycle factors, computed the same way for every zone; forecast from generation forecasts.
- **Wear is an expected failure cost:** heat speeds up aging (AF on GPU temperature), and a Weibull hazard with shape β > 1 makes the same hour cost more on an older card. V is the card's current market value, C\_restart the lost work since the last checkpoint; ρ = 1 adds a replacement card's manufacturing CO₂ only if failed cards get replaced.
- **Symbols:** job j needs k GPUs on one server n with N GPUs; m jobs share the server; θ temperatures; a effective age; η and β Weibull scale and shape; E\_a activation energy (\~0.7 eV is a common assumption); λ carbon price; C\_move a one-time cost for sending a job's data to a site other than its owner's before it starts (never mid-run).

**Decisions**

| Question | Decision |
| --- | --- |
| Scope | Operating existing hardware; purchases only appear in the reported capacity impact |
| Carbon price λ | EU ETS price fetched daily: the free EUA spot code `EU_CARBON_EUR` on [OilPriceAPI](https://www.oilpriceapi.com/eu-carbon-futures-api) read €82.16/t on 19 Nov 2026; results also shown for higher internal carbon prices |
| Job types | Simulated classes: training, fine-tuning, batch inference, online inference; labelled on screen |
| Deadlines | Hard rule, checked against 1.5× expected runtime plus transfer time. Slack by class (assumption): training and fine-tuning submit + max(4× duration, 24 h); batch inference submit + 24 h; online inference runs now. If nothing fits: fastest free GPU now, flagged |
| Time step | 15 minutes, matching Rebase day-ahead prices; last slot partial |
| Carbon signal | Average (location-based) carbon intensity; marginal-vs-average caveat stated in the pitch ([study](https://arxiv.org/html/2411.06560v3)) |
| Hard constraints | Job memory per GPU ≤ card memory; k free cards on one server; card supports the job's precision; deadline met; no site switch mid-run (a job stays on the site and cards it was first given until it finishes) |

**Server overhead and cooling**

- **Server overhead is large:** a DGX H100 is rated at 10.2 kW max while its 8 GPUs are limited to 5.6 kW, so up to \~4.6 kW goes to CPUs, memory, NVSwitches, networking and fans ([NVIDIA](https://docs.nvidia.com/dgx-superpod/design-guides/dgx-superpod-data-center-design-h100/latest/planning.html), our arithmetic). With one GPU busy in an 8-GPU server, idle GPUs and the platform drew 80–86% of server power ([NVIDIA](https://developer.nvidia.com/blog/?p=125572)).
- **Consequences for scheduling:** with host power split into idle and active, a job on a server that is already running pays only its extra power, while the first job on a sleeping server pays the wake-up power, so packing jobs pays off. Slower cards accumulate their extra power for longer.
- **Cooling follows outdoor temperature:** free-cooling sites run at about PUE 1.05–1.15, mechanical cooling at 1.4–1.8 ([AKCP](https://www.akcp.com/FreeCoolingTool/help.html)); one operator uses full free cooling below 8 °C and mixed mode between 8 and 18 °C ([online.net](https://pue.online.net)). Temperature per site and hour comes from Open-Meteo, over the same forecast window as prices.
- **Real deployment:** read whole-server power from Redfish/IPMI rather than rated wattage; rated power overstated H100 GPU energy by 13–32% in NVIDIA's tests, and nvidia-smi has about ±5% error.

**Demo site defaults (assumptions, labelled on screen)**

| Site type | PUE free / mechanical | Host power idle / active | GPU idle power | Stays on when idle? | Price adder (fees, taxes) |
| --- | --- | --- | --- | --- | --- |
| Datacenter with free cooling | 1.10 / 1.40 | 0.8 / 1.5 kW per 8-GPU server | \~10% of TDP | Yes | €10–20/MWh |
| University server room | 1.50 / 1.50 (mechanical only) | 0.8 / 1.5 kW per 8-GPU server | \~10% of TDP | Yes | €10–20/MWh |
| Home or office rig | 1.00 / 1.00 | 50 / 150 W per PC | \~10% of TDP | No | €50–100/MWh |

All values are placeholders to replace with measurements. The DGX H100 spec allows up to \~4.6 kW of non-GPU power at full load, so 1.5 kW is a moderate starting point.

**Left out for now:** humidity effects on PUE, waste-heat credits, network energy for data transfer (only a flat cost and delay are kept). Re-plan every hour as forecasts update; only jobs that have not started can change site, and running jobs stay where they are until they finish.

**Evaluation plan**

- Backtest with information available at the time: published day-ahead prices plus CI forecasts. Perfect hindsight only as an upper bound.
- **Operational baseline:** every job runs immediately at its owner's site on the owner's own GPUs (no pooling, no time shifting). Also compare lowest price only and lowest carbon only.
- **Capacity baseline:** without pooling, each owner buys enough GPUs to meet its own deadlines; the difference to the pooled schedule is GPUs not bought.
- Metrics: € and CO₂ per job (CO₂ always shown separately from €), share of work on old cards, deadline fallbacks, GPUs not bought and manufacturing CO₂ avoided.
- Sensitivity: carbon price (ETS up to 4× ETS), Weibull β and η and card values, embodied CO₂ range, deadline slack.
- Related work to cite: [GreenLLM](https://arxiv.org/html/2412.20322v1) (up to 40.6% less carbon by mixing old GPUs into LLM serving) and [Junkyard Computing](https://arxiv.org/abs/2110.06870) (Computational Carbon Intensity metric).

**What a first numeric test shows** (Python check with placeholder parameters, Dec 2026)

- **Carbon barely moves Nordic decisions at the ETS price:** carbon is \~2–5% of the per-kWh cost in SE1/SE3 but \~20–30% in DE/PL. Inside the Nordics the score is price-driven; carbon mainly steers work away from DE/PL. Part of the ETS cost is also already in wholesale prices where fossil plants set the price.
- **Old cards lose in the same zone but can win across zones:** per unit of training work, A100 to RTX 3090-class cards draw \~1.5–3× the energy of an H100 once host power is included. Among idle cards in one zone the engine picks new cards first; old cards win on spare capacity, a cheaper or cleaner zone, or lower wear cost. Across zones, an old card wins on electricity when (price + fees) in its zone ÷ (price + fees) in the new card's zone < the new card's energy ÷ the old card's energy for the same work. With placeholder speeds, its zone must be cheaper by about 35% (A100), 64% (V100) or 66% (RTX 3090-class). Real gaps reach that: SE2 averaged €10.9/MWh and SE4 €61.7/MWh in week 13 of 2026. Grid fees shrink the gap (adding €15/MWh to both raises the SE2/SE4 ratio from 0.18 to 0.34), and the wear term can decide the winner.
- **Wear can be as large as electricity:** Llama 3's GPU and HBM interruptions imply ~~1×10⁻⁵ per GPU-hour (~~9% per GPU-year, many transient). If even 10% were card losses, an H100's expected failure cost (~~€0.02/h) is over half its SE3 electricity cost (~~€0.04/h). This term needs the sensitivity sweep.
- **The old deadline rule left no room:** with deadline = 2× duration and a 1.5× runtime buffer, any card slower than the one a trace job ran on was infeasible, hence the wider slack above.
- **PUE function behaves as intended:** 1.10 below 8 °C, 1.25 at 13 °C, 1.40 above 18 °C.

**Model inputs to collect**

| Input | Source | Status |
| --- | --- | --- |
| Day-ahead prices, 15 min, per zone | Rebase Grid API | Real |
| Generation by type per zone (→ CI) | Rebase / ENTSO-E + IPCC factors | Real |
| Wind and solar generation forecasts (→ CI forecast) | Rebase forecasts; check zone coverage | Real |
| Outdoor temperature per site, history and forecast | Open-Meteo | Real |
| Carbon price λ | OilPriceAPI free EUA spot `EU_CARBON_EUR` | Real, daily |
| GPU specs: TDP, memory, FLOP/s by precision, memory bandwidth | Epoch AI ML Hardware CSV | Real |
| Speed per job class | Derived from Epoch specs; MLPerf results can calibrate | Derived |
| Jobs: duration, GPU count, GPU memory, GPU type | Alibaba 2020 trace; confirm the GPU type field on download | Real |
| Data size per job | HPE sustain-cluster preprocessing estimate | Derived |
| Fleet: sites, zones, cards, ages, server sizes | Our synthetic fleet table | Assumed |
| GPU active and idle power, host idle and active power | Site defaults table; anchored on NVIDIA specs and measurements | Assumed |
| PUE and price adder per site type | Site defaults table | Assumed |
| Card market value V | Used-market prices or rental indexes | Assumed |
| Weibull β and η, E\_a, GPU temperature | Titan dataset for the shape; \~0.7 eV | Assumed |
| Checkpoint, restart, move and cycle costs | Flat values | Assumed |

## Electricity and carbon data

Rebase gives prices and generation mix for every zone; carbon intensity is computed from that mix with IPCC lifecycle factors, the same method a 2026 Nordic paper uses.

| Source | What it gives | Access | Use in the build |
| --- | --- | --- | --- |
| [Rebase Grid API](https://grid.rebase.energy/docs/v1/guides/quickstart/) | Day-ahead prices (15-min), generation by type, load, flows, forecasts; zones like `SE-SE3`, `NO-NO1`, `DK-DK1` | Open, key optional (`X-API-Key`); 20 req/min open, 240 with signup | Main feed: prices and mix per zone |
| [ENTSO-E Transparency](https://transparency.entsoe.eu) | The original source behind Rebase | Free token | Fallback if Rebase misses a series |
| [HF: Sweden power market](https://huggingface.co/datasets/Elpriser/sweden-power-market) | SE1–SE4 prices and generation from ENTSO-E, 2018 → Nov 2026, Parquet, CC BY 4.0 | Direct download | Long history to train the forecaster offline |
| [Nordic per-zone carbon intensity (arXiv 2608.29717)](https://arxiv.org/pdf/2608.29717) | Method + code (Apache-2.0, [Zenodo](https://doi.org/10.5281/zenodo.21042581)) for zone CI from ENTSO-E mix | Open | Copy the factor table and method |
| [IPCC AR5 lifecycle factors](https://en.wikipedia.org/wiki/Life-cycle_greenhouse_gas_emissions_of_energy_sources) | gCO₂e/kWh: coal 820, gas 490, hydro 24, nuclear 12, wind 11–12, solar 48 | Public | Mix → carbon intensity |
| [Electricity Maps datasets](https://portal.electricitymaps.com/datasets) | Hourly flow-traced CI 2021–2024 per zone | Free account, 5 free downloads (non-commercial) | Cross-check our CI; includes imports |
| [Electricity Maps free API](https://electricitymaps.com/free-tier) | Live CI and 72 h forecasts | Free personal tier, limited zones | Optional live demo signal |
| [Ei weekly market reports](https://ei.se) | Weekly Nordic spot price tables per zone | Public PDFs | Quotable price spreads for the pitch |

**Numbers worth quoting**

- **Nordic zones are all clean:** 2025 production-based CI ranges from 14.5 g/kWh (SE3) to 39.7 (NO4). SE1 is 20.6, SE2 20.1, SE4 17.4.
- **Neighbors are not:** Germany averaged about 329 g/kWh in 2025 ([Electricity Maps](https://www.electricitymaps.com/year-review)); Poland about 677 g/kWh with a €105.8/MWh mean price ([Electricity Maps](https://www.electricitymaps.com/grid-in-review-2025/poland)).
- **Swedish price spread is large:** in week 13 of 2026, SE2 averaged 10.9 €/MWh and SE4 61.7 ([Ei](https://ei.se/download/18.57f5ca4719d24e23ab46042/1774937655983/L%C3%A4get-p%C3%A5-elmarknaden-vecka-13-2026.pdf)).
- **So:** within the Nordics, routing mostly saves money; routing away from Germany or Poland saves carbon.

**Caveats:** the Nordic paper's CI excludes imports and exports, which its authors call the main limitation. It also found simple SARIMA beat gradient boosting for CI forecasts, and clean-hour ranking is weak in SE1/SE2 but strong in SE3/SE4.

## Hardware data

NVIDIA publishes a verified manufacturing footprint for the H100 board, and Epoch AI publishes specs for 180+ accelerators; consumer-card footprints exist only as estimates.

&#91;embedded content: our arithmetic · NVIDIA HGX H100 PCF (1,312 kg per 8-GPU board, 5,600 W) · Nordic CI: arXiv 2608.29717 (production-based, 2025) · DE/PL: Electricity Maps 2025 (flow-traced)\]

This is the system-level argument for using existing cards. On a clean grid, the CO₂ from making the chip is as big as years of running it, so getting more work out of hardware that already exists matters. On a coal-heavy grid, electricity dominates and efficiency matters more. The figure counts only the GPU board's share, not the rest of the server, so the real manufacturing share is higher.

| Source | What it gives | Access | Use in the build |
| --- | --- | --- | --- |
| [NVIDIA HGX H100 PCF](https://images.nvidia.com/aem-dam/Solutions/documents/HGX-H100-PCF-Summary.pdf) | 1,312 kg CO₂e per 8-GPU baseboard, cradle-to-gate, ISO-aligned, 5,600 W typical ([per-phase breakdown](https://www.climatiq.io/data/product/nvidia-corporation-hgx-h100-7c59c0ff-9826-464c-b440-5ba41fe9ac67)) | Public PDF | Anchor number for datacenter GPUs |
| [NVIDIA HGX B200 PCF](https://images.nvidia.com/aem-dam/Solutions/documents/HGX-B200-PCF-Summary.pdf) | 2.27 t CO₂e per board; NVIDIA reports embodied carbon per exaflop falls from 0.66 to 0.50 g ([blog](https://developer.nvidia.com/blog/nvidia-hgx-b200-reduces-embodied-carbon-emissions-intensity)) | Public PDF | "New hardware" option in the trade-off |
| [Epoch AI ML Hardware](https://epoch.ai/data/machine-learning-hardware) | FLOP/s, TDP, memory, release date, price for 180+ GPUs/TPUs | CSV, CC BY | Performance and power per card type |
| [Per-GPU embodied estimates (arXiv 2605.14624)](https://arxiv.org/pdf/2605.14624) | Table: V100 130, A100 150, H100 200, RTX 4090 120 kg CO₂e (mostly extrapolated) | Open paper | Ranges for older and consumer cards |
| [Boavizta API](https://github.com/boavizta/boaviztapi) | Open embodied-impact model for servers, CPUs, RAM, disks, some GPUs | Docker or pip, AGPL | Server and RAM share of embodied CO₂ |
| [A100 cradle-to-grave LCA (arXiv 2509.00093)](https://arxiv.org/pdf/2509.00093) | First multi-criteria LCA from primary A100 data; chip is the largest contributor | Open paper | Credibility for the A100 tier |
| [Google TPU LCA (arXiv 2502.01671)](https://arxiv.org/pdf/2502.01671v1.pdf) | Cradle-to-grave method splitting embodied vs operational per FLOP | Open paper | Method to cite for the cost engine |
| [Graphics-card production trend (arXiv 2607.01258)](https://arxiv.org/abs/2607.01258) | Dataset of NVIDIA workstation card production impacts, 2013–2025, rising over time | Open paper | Supports "each new card costs more to make" |
| [Vast.ai public pricing feed](https://vast.ai/pricing.md) and [market metrics](https://docs.vast.ai/host/market-metrics) | Hourly GPU prices; supply, demand and location history per GPU model | Feed free with attribution; metrics need a key | Real price per GPU-hour by card and country |

## Wear and reliability data

No public dataset tracks a GPU's wear from telemetry, but three field studies give real failure rates and show heat drives failures, which is enough to calibrate a simple, labelled aging model.

| Source | What it shows | Access | Use in the build |
| --- | --- | --- | --- |
| [Titan GPU lifetimes (ORNL, SC20)](https://doi.ccs.ornl.gov/dataset/4aa54c30-3d51-5443-b839-88a130e4c713) | 100,000+ GPU-years of failure history; reliability depends strongly on heat dissipation and job scheduling ([code](https://github.com/olcf/TitanGPULife)) | Data + R code, open | Fit a survival curve; temperature as the main wear driver |
| [Delta A100/H100 resilience (arXiv 2503.11901)](https://arxiv.org/abs/2503.11901v3) | 11.7M GPU-hours over 2.5 years; H100 memory errors 3.2× more frequent than A100; GPU errors often kill jobs | Open paper | Per-generation error rates; old cards are not automatically less reliable |
| [Meta Llama 3 training report](https://datacenterdynamics.com/en/news/meta-report-details-hundreds-of-gpu-and-hbm3-related-interruptions-to-llama-3-training-run) | 419 unexpected interruptions in 54 days on 16,384 H100s; 148 from faulty GPUs, 72 from HBM3 memory | Public | Pitch line: failures are frequent and costly |
| [Delta overprovisioning finding](https://ar5iv.labs.arxiv.org/html/2503.11901) | Clusters need 5–20% spare GPUs to absorb failures | Open paper | Why wear-aware routing saves hardware |

**Wear model for the demo (simulated, say so on screen):**

- Each card has an effective age in full-load hours; heat speeds up aging through an Arrhenius factor on GPU temperature.
- A Weibull hazard with shape β > 1 turns age into failure risk, so the same job hour costs more on an older card. Fit the shape loosely to the Titan heat finding; Llama 3's interruption rate (\~1×10⁻⁵ per GPU-hour, many transient) is an upper bound for the scale.
- Wear cost = added hazard × (card's market value + lost work since the last checkpoint), plus a small cost per start/stop cycle. A replacement card's manufacturing CO₂ is added only if failed cards get replaced. Formulas are in the Cost model section.
- Tell the judges this is where real telemetry (temperature, ECC errors, power) would plug in, which is ABB's condition-monitoring theme.

## Workload data

The job queue does not have to be invented: several public GPU cluster traces give real job sizes, durations and arrival patterns.

| Trace | Size | Why it fits | Link |
| --- | --- | --- | --- |
| Alibaba PAI 2020 | 6,742 GPUs, 2 months, \~1.26M jobs | Already preprocessed for geo-scheduling in the HPE benchmark (15-min arrivals, duration, GPU and memory requests); easiest start | [cluster-trace-gpu-v2020](https://github.com/alibaba/clusterdata/tree/master/cluster-trace-gpu-v2020) |
| Alibaba ASI 2026 | 155,410 GPUs, 6 months, 14M jobs, 11+ GPU models | Newest and largest; strong daily cycles; median job runs 5 hours, long enough to move in time | [cluster-trace-gpu-v2026](https://github.com/alibaba/clusterdata) |
| Acme (Shanghai AI Lab) | 2 clusters, 6 months, 470k GPU jobs, includes GPU power files | Has power data, useful for energy per job | [AcmeTrace](https://github.com/internlm/acmetrace) |
| Helios (SenseTime) | 6,416 GPUs, 6 months, 3.36M jobs | Second independent source for robustness | [HeliosArtifact](https://github.com/S-Lab-System-Group/HeliosArtifact) |
| Microsoft Philly | 2-month multi-tenant DNN training trace | Classic baseline used in many scheduler papers | [philly-traces](https://github.com/msr-fiddle/philly-traces) |

**For the demo:** take a 1–2 week slice of Alibaba 2020, keep jobs of 15+ minutes, and convert each job's runtime to H100-equivalent hours using the GPU type it ran on. Deadlines by class (assumption; report results against them): training and fine-tuning submit + max(4× duration, 24 h); batch inference submit + 24 h; online inference runs now.

## How training jobs are split, and what we route

We route whole jobs to one site and move them in time with checkpoints; splitting one training run across sites is out of scope because GPUs in different places cannot sync fast enough.

**Ways a training job is split across GPUs** (large runs combine them)

| Method | What is split | Network it needs | Typical scope |
| --- | --- | --- | --- |
| Data parallelism | The data; every GPU holds the full model and gradients are averaged every step | High bandwidth, every step | Across servers in one cluster |
| Sharded data parallelism (FSDP / ZeRO) | Data plus the model's weights and optimizer state | Even more traffic than plain data parallelism | One cluster |
| Tensor parallelism | Single matrix operations inside each layer | Extremely fast links (NVLink) | Inside one 8-GPU server |
| Pipeline parallelism | Layers, run as an assembly line | Moderate; some GPUs idle while the pipeline fills | Across servers |
| Expert parallelism | The experts of a mixture-of-experts model | High | One cluster |

**Why not across sites:** all of these assume fast, low-latency networking inside one building. Between sites, GPUs would spend most of their time waiting. Research is working around this: low-communication training such as Google DeepMind's DiLoCo lets each site train alone for hundreds of steps and sync rarely, and Prime Intellect used a similar approach to train a \~10B-parameter model across continents. Federated learning works similarly where data cannot move. We present this as future work, not part of the prototype.

**What it means for the build**

1. **Route whole jobs.** Each job runs on one site's GPUs. This covers most real work: fine-tuning, smaller training runs, batch inference, evaluations. The Alibaba traces show most jobs request only a few GPUs.
2. **Move jobs in time with checkpoints.** Training jobs save checkpoints regularly, so a job can pause in expensive hours and resume later on the same cards. Jobs never switch sites mid-run: each job stays where it was first placed until it finishes.
3. **Give each job a flexibility flag** in the job queue:
   - *Can pause:* checkpointed training, batch inference; the scheduler may split it into time blocks.
   - *Must run in one go:* short jobs, latency-bound inference; scheduled as one block.
   - *Must stay local:* data that cannot leave its site; only moved in time.
4. **State the limit in the pitch.** Frontier-scale training needs one tightly connected cluster and is out of scope.

## Context data and reusable code

The biggest shortcut is HPE's open-source geo-scheduling simulator, which already loads Alibaba jobs, prices, carbon and weather; the rest is evidence for the pitch.

**Reusable code**

- **[HPE sustain-cluster (DCcluster-Opt)](https://github.com/HewlettPackard/sustain-cluster)**: a Gymnasium simulator for routing AI jobs across 20+ grid regions, trading cost, carbon, energy, water and SLA. It ships Alibaba 2020 preprocessing, price/carbon/weather loaders, rule-based baselines (lowest carbon, lowest price) and RL agents ([paper](https://arxiv.org/pdf/2511.00117)). It has no hardware wear or embodied carbon: that gap is our contribution. Its best RL agent violated about 25% of SLAs by deferring too much, a warning for our own tuning.
- **[codecarbon](https://github.com/mlco2/codecarbon)**: already ships the per-zone Nordic carbon values from the 2026 paper (v3.3.1).

| Source | What it gives | Use in the build |
| --- | --- | --- |
| [Open-Meteo](https://open-meteo.com/) | Hourly historical and forecast temperature, wind, solar; free, no key | Cooling overhead per site; wind/solar as forecaster features |
| [NREL HPC data center PUE timeseries](https://catalog.data.gov/dataset/nlr-hpc-facility-power-usage-effectiveness-pue-data) | Measured PUE with outdoor temperature and humidity, CC BY | Fit PUE as a function of outdoor temperature |
| [Nordic free cooling](https://w.media/special-feature-just-chill-cooling-innovations-in-nordic-data-centers-setting-new-sustainability-standards/) | Up to 8,000 free-cooling hours a year; facility PUE as low as 1.09 | Default PUE for Nordic sites |
| [Cast AI 2026 report](https://dev.to/ntctech/gpu-utilization-is-becoming-the-new-cloud-waste-crisis-4433) | Average GPU utilization 5% across \~23,000 cloud Kubernetes clusters, measured | Headline idle-capacity number (say "cloud Kubernetes clusters") |
| [VentureBeat Pulse survey](https://cryptobriefing.com/venturebeat-survey-enterprises-idle-gpus/) | 81% of 68 production AI enterprises at ≤50% GPU utilization | Directional support; small sample |
| [ClearML 2025–26 report](https://hackernoon.com/nearly-half-of-enterprises-waste-millions-on-underutilized-gpu-capacity) | Nearly half of enterprises waste millions on idle GPUs while teams queue | Shows the coordination gap |
| [Silicon Data H100 index](https://fourweekmba.com/ai-nvidia-h100-rent-hits-2-88-an-hour-up-44-since-december/) | Neocloud H100 rent $2.88/GPU-hour on 24 Oct 2026, up from $2.00 in Dec 2025; hyperscaler H100 $7.17 | Price of a GPU-hour in the cost engine; "market is tight" line |
| [Epoch AI GPU Clusters](https://epoch.ai/data/gpu-clusters) | 500+ clusters with location, hardware, power, cost (CSV, daily) | Optional: real site list for the map |

## 24-hour build plan

Four parallel workstreams that meet at hour 12 for a first end-to-end run; split them across however many people you have.

| Workstream | Hours 0–6 | Hours 6–12 | Hours 12–20 | Output |
| --- | --- | --- | --- | --- |
| Data | Pull 2–4 weeks of prices and mix for SE1–SE4, NO1, FI, DE-LU, PL from Rebase; compute CI with IPCC factors | Cache to Parquet; Open-Meteo temps per site | Fill gaps; sanity-check CI against the Nordic paper | One tidy table: zone × hour × price, CI, temp |
| Models | CI forecaster (persistence, then SARIMA/LightGBM) on the HF Sweden history; prices use published day-ahead values | CI forecast 24–72 h per zone; price forecast only beyond the published day-ahead horizon; report error vs baseline | Wear model: Weibull hazard, heat factor, start/stop cost | Forecasts + wear cost function |
| Engine | Fleet table (6–10 sites, mix of old/new cards, Epoch specs, embodied ranges); Alibaba job slice with deadlines | Cost engine + greedy merit-order scheduler; operational and capacity baselines | Optional small LP; sweep CO₂ vs € weight | Schedule + savings numbers |
| Front end | Map + timeline skeleton with fake data | Wire to engine output | Savings panel, cross-zone replay, LLM explain panel | Demo app |

Hours 20–24: freeze features, run the final scenario, record the video, write the README with every assumption listed.

- [ ] Rebase pull works for all zones
- [ ] CI matches the Nordic paper within a few g/kWh
- [ ] Forecaster beats the naive baseline
- [ ] Scheduler beats the baseline on € and CO₂
- [ ] Cross-zone replay shows the old card overtaking the new one when the price gap opens
- [ ] Every simulated input labelled on screen

## Risks and assumptions

The grid data is real; the fleet, wear and deadlines are assumptions, and the demo must say so.

| Item | Status | What to say |
| --- | --- | --- |
| Prices, generation mix, CI per zone | Real (Rebase / ENTSO-E) | Production-based CI ignores imports; Electricity Maps flow-traced data is the cross-check |
| Job sizes and arrivals | Real (Alibaba trace) | Deadlines are our rule |
| GPU embodied CO₂ | H100 verified by NVIDIA; older and consumer cards estimated | Show ranges; result should hold across them |
| Wear model | Simulated Weibull hazard; can be as large as electricity cost in the Nordics | Show the sensitivity sweep; real telemetry plugs in here |
| Idle availability of sites | Assumed windows | Prediction of idle time is future work |
| Data movement | Ignored or flat cost | Large datasets reduce how far jobs can move |
| Rebound effect | Not modelled | Cheaper compute can raise total use; say it yourselves |
| Rebase rate limit | 20 req/min open | Sign up for 240 req/min and cache early |

**Open questions for the team**

- How many sites and cards in the demo fleet? Six to ten keeps the map readable.

## Sources

All sources are linked in the tables above. Key ones: [Rebase Grid API docs](https://grid.rebase.energy/docs/v1/guides/quickstart/) · [Nordic per-zone CI paper](https://arxiv.org/pdf/2608.29717) · [NVIDIA HGX H100 PCF](https://images.nvidia.com/aem-dam/Solutions/documents/HGX-H100-PCF-Summary.pdf) · [Epoch AI hardware data](https://epoch.ai/data/machine-learning-hardware) · [Titan GPU lifetimes](https://doi.ccs.ornl.gov/dataset/4aa54c30-3d51-5443-b839-88a130e4c713) · [Alibaba cluster traces](https://github.com/alibaba/clusterdata) · [HPE sustain-cluster](https://github.com/HewlettPackard/sustain-cluster).
