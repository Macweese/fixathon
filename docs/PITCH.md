# Pitch notes

A draft, written by an AI session. The team must read it, change it and say it in its own words.

The numbers on this page come from `saved_data/results.json` (made at 2026-12-05 03:29 UTC). The app shows the same numbers. The last section says what an independent check found, and what nobody checked.

## What we hand in

The complete rules and our plan for Saturday are in [SUBMISSION.md](SUBMISSION.md).

| Question | Answer |
|---|---|
| What do we hand in? | A Google Slides deck with six slides, a demo video with a voice, and a link to the prototype |
| Which track? | Track 2A: ABB, Reinvent Industrial Processes |
| How long is the video? | 45 to 60 seconds |
| When is the deadline? | Saturday 5 December 2026, 16:00, Stockholm time. There are no extensions. |
| Where do we hand it in? | In a Google Form. The organisers give the link on 5 December. One person fills it in for the team. |

## The pitch in one minute

**The problem.** A compute job runs on the GPUs of its owner, as soon as it arrives. If these cards are busy, the job waits, and the owner buys more cards. At the same time other GPUs are idle, in places where power is cheaper and cleaner. And making a GPU causes CO2 before it runs its first job: 164 kg CO2e for one H100 (NVIDIA).

**Our idea.** A router for compute jobs. For each job it looks at every free GPU at every site and every start time. Each choice gets one cost in EUR: electricity + carbon price x CO2 + expected hardware wear + the cost of moving the data. The router takes the cheapest choice that meets the deadline.

**What the prototype shows.**

1. It reads real data: day-ahead prices and generation for eight zones in 15-minute steps (ENTSO-E, with the Rebase Grid API), the outside temperature (Open-Meteo), one week of GPU jobs (Alibaba trace), GPU specs (Epoch AI) and the EU carbon price.
2. It replays one week: 9,046 real jobs on an invented fleet of 136 GPUs at 8 sites, from Lulea to Warsaw.
3. It compares four strategies on the same jobs: the usual way (each job at once, on its owner's cards), lowest price only, lowest carbon only, and ours.
4. It plans only with what is known when a job arrives: the published day-ahead prices and the grid carbon of the last day.
5. The app shows each decision: a timeline for each card, the savings, and a replay of one real day.

**The result** (9,046 jobs that arrive from 23 to 29 November 2026, carbon price 84.12 EUR/t, change against the baseline):

| Strategy | Cost (EUR) | Change | CO2 from electricity (kg) | Change | Energy (kWh) | Late jobs | Moved jobs |
|---|---|---|---|---|---|---|---|
| Baseline: at once, at home | 1,748 |  | 1,296 |  | 7,008 | 1,568 | 0 |
| Lowest price only | 1,492 | -15 % | 872 | -33 % | 6,790 | 268 | 6,771 |
| Lowest carbon only | 1,755 | +0 % | 772 | -40 % | 7,790 | 325 | 6,814 |
| **Ours: all costs together** | 1,412 | -19 % | 863 | -33 % | 6,765 | 273 | 3,489 |

The cost is the cost of the model: electricity 1,205 EUR + carbon price 73 EUR + wear 65 EUR + moving data 70 EUR for our router. The electricity part alone falls by 24 %.

**The message.**

- Our router cuts the cost by 19 % and the CO2 from electricity by 33 %, on the same jobs and the same cards.
- It needs two levers together. If jobs only wait for good hours at home, the cost changes by -7.5 % and the CO2 by -0.6 %. If jobs only move and never wait, the cost changes by +2.1 % and the CO2 by -16.9 %. Moving gives the CO2 cut. Waiting gives the money.
- **The price is waiting.** With our router, a job that can wait starts a median of 20.5 hours after it arrives. In the baseline it is 4.0 hours. 71 % of all jobs start more than 12 hours after they arrive (baseline: 33 %). 273 jobs find no place that keeps our deadline rule (baseline: 1,568, in this run).
- "Lowest carbon only" has the lowest CO2 (772 kg), but it costs as much as the baseline. It sends work to slow cards on clean grids and uses 15 % more energy than our router.
- Old cards get more work: the A100 and V100 cards do 40 % of the work, against 25 % in the baseline. The replay of one day shows why. On 25 November an A100 in Lulea needs 2.0 times the energy of an H100 in Frankfurt for the same job. But it is the cheaper choice for 86 of 96 start times, because power cost 95 EUR/MWh in Lulea and 245 EUR/MWh in Frankfurt in that week. The cheaper card changes 1 time on that day.
- Fewer new GPUs (an illustration): at the peak of the week, the owners need 470 more GPUs if each one works alone, and 135 as one pool.

**Say this with the result.** "On one real week of prices and grid carbon, with real job sizes but an invented fleet and invented deadlines, our router lowers the cost of the model by 17 to 21 % and the CO2 from electricity by 25 to 41 %, over five random draws of the job classes. In the run that we show it is 19 % and 33 %. It does this by moving work to cheap and clean zones, and by letting jobs wait inside their deadline. The cost number assumes that moving a job costs 2 cents."

The claim is the direction and the method. The claim is not the size of the numbers. The week is small: the saving is 336 EUR on 136 cards.

## How strong is the result?

**The cost of moving a job is a placeholder, and the cost saving depends on it.** We have no source for it. The CO2 saving holds. The cost saving does not:

| Cost of one move (EUR) | Our cost (EUR) | Cost against the baseline | CO2 against the baseline | Moved jobs |
|---|---|---|---|---|
| 0.02 | 1,412 | -19 % | -33 % | 3,489 |
| 0.05 | 1,478 | -15 % | -31 % | 2,407 |
| 0.10 | 1,569 | -10 % | -28 % | 1,737 |
| 0.20 | 1,689 | -3 % | -26 % | 1,263 |
| 0.50 | 1,970 | +13 % | -21 % | 968 |

So: lead with the CO2. Say the cost number with its condition. The router costs more than the baseline when a move costs 0.50 EUR. The reason: the jobs are small. A typical job costs a few cents of electricity.

**Other random draws of the job classes** (the trace does not say which job is training and which is inference, so we draw it): the cost changes by -19.2 %, -17.2 %, -19.5 %, -20.7 %, -19.3 % and the CO2 by -33.4 %, -25.2 %, -41.1 %, -39.4 %, -39.6 %. The number of late jobs is not stable: ours 273, 468, 322, 273, 1,088, baseline 1,568, 2,026, 1,549, 1,241, 1,672. Say "273 against 1,568 in this run", not more.

**A higher carbon price:** at 2 times the price our cost is 1,483 EUR against 1,858 EUR. At 4 times it is 1,621 against 2,076 EUR.

**A much harsher wear model** (5 times the failure rate): 1,585 against 1,892 EUR. Our router stays the cheapest strategy.

**Perfect knowledge of the week:** the same scheduler would pay 1,357 EUR. That is 3.9 % less than our plan. So a better forecast can add little.

## What is real and what is an assumption

Show this table. Judges trust a team that knows the limits of its work.

| Input | Type | Source |
|---|---|---|
| Day-ahead prices, 15 minutes, 8 zones | Real data | ENTSO-E Transparency Platform, read with the Rebase Grid API |
| Generation for each fuel | Real data | Same |
| Carbon intensity | Calculated from real data | Generation x emission factors (IPCC 2014; Electricity Maps for one fuel type in Sweden). Imports are not counted. |
| Outside temperature | Real data | Open-Meteo |
| Job sizes, lengths, arrival times | Real data | Alibaba GPU cluster trace 2020 (CC BY 4.0), one week, 9,046 jobs |
| GPU power limit, memory, speed | Published values | Epoch AI hardware table |
| Carbon price | Real data | EU ETS allowance price: 84.12 EUR/t on 2026-12-05 |
| Shape of the failure curve | Fitted to real data. A bad case. | Titan GPU lifetimes, Oak Ridge National Laboratory: 30,207 boards |
| CO2 of making a GPU (164 kg) | Published value for the H100 | NVIDIA HGX H100 product carbon footprint: 1,312 kg for 8 GPUs. Other cards: estimates. |
| The fleet: sites, servers, cards, ages, values | Assumption | A scenario that we invented: old cards in the cheap north, new cards in the south |
| Class, deadline and home site of each job | Assumption | Our rules. The trace does not have them. |
| PUE, grid fees, idle power, GPU temperature | Assumption | Defaults for each type of site |
| Scale of the failure curve | Assumption | The Titan fit, read as full-load hours |
| Cost of a restart, a start and a move | Assumption | Placeholders with no source |
| Runtime of a job | Assumption | The scheduler knows it exactly when the job arrives. A real one has an estimate. |

## Questions that a judge can ask

**"Waiting is free in your model. Is the saving real?"**
The cost saving comes from waiting, and we say so. A job that can wait starts a median of 20 hours after it arrives, inside its 24-hour deadline. A pool that never waits saves no money in our test (+2.1 % cost), but it still cuts the CO2 (-16.9 %). An owner sets the deadline of each job. A job with no room to wait runs at once.

**"You invented the fleet. Did you build it so that moving pays?"**
The fleet is a scenario: old cards in the cheap north, new cards in the dear south. This helps the story, and we say so. A check without two of our rig assumptions (rigs that sleep, and a higher grid fee for rigs) still gave about -15 % cost and -30 % CO2. We did not test another fleet layout.

**"Is the baseline fair?"**
It is simple: each job queues for its owner's cards, first come, first served. A real operator may run urgent jobs first, so fewer of its jobs would be late. Against an owner who already waits for good hours at home, our router still saves: that owner is at -7.5 % cost and -0.6 % CO2 against the baseline.

**"Where is the AI?"**
The router is optimisation and statistics. It is not a neural network. The statistics: a failure curve that we fitted to the Titan data. We also built a machine learning forecast of the grid carbon (LightGBM) for our first design, but the router does not need it: planning with published prices and the carbon of the last day costs only 3.9 % more than perfect knowledge. AI coding agents wrote much of the code. A person merged each change.

**"Do you look into the future?"**
No. When a job arrives, the scheduler knows the day-ahead prices that are published at that time. The next day is known from 16:00 UTC. After that it expects the prices of the last known day again. For the grid carbon it uses the last 24 hours that it knows. An independent check added 1,000 to every later price and carbon value, for 8 arrival times. The plan did not change. Two things it does know: the exact runtime of the job, and the temperature.

**"Why does an old card win at all? It needs more energy."**
It wins only when the power in its zone is cheap enough. In our week, power in Lulea cost 95 EUR/MWh on average and in Frankfurt 245 EUR/MWh. An A100 in Lulea was the cheaper choice for 83 % of all start times of the week. The older V100 in Lulea was cheaper for 19 % of them.

**"Are these prices real? They are very high."**
They are the values of our source for that week. The week is dear: in Lulea the mean price was 95 EUR/MWh in the week and 50 EUR/MWh over the 30 days of our data. We did not check the prices against a second source.

**"Is the wear cost real?"**
The shape of the failure curve is fitted to real failures of 30,207 GPU boards (Titan). These boards had a defect, so it is a bad case. The scale and the value of each card are assumptions. Wear is small in the result: 65 EUR of 1,412 EUR. With a model that is 5 times harsher, our router still wins. A real operator puts in its own sensor data here. This is condition monitoring for a GPU fleet.

**"What does it cost to move a job?"**
We do not know. We use 0.02 EUR and 30 minutes for each move. The table above shows what happens when it costs more. Large data sets would also limit how far a job can move.

**"927 new GPUs for a fleet of 136? That cannot be right."**
It is the sum of eight peaks: each owner alone buys for its own worst 15 minutes, and the peaks are at different times. It is an illustration of bursts, not a forecast. The careful number: owners that already let jobs wait need 470 more cards alone and 135 as one pool.

**"Why do you ignore imports in the carbon intensity?"**
We count only the electricity that is made in the zone. This is a known limit.

**"Does cheaper compute not lead to more compute?"**
Yes, it can. This rebound effect is not in our model.

## Do not say this

- **"We save 792 GPUs" or "130 tonnes of CO2 from manufacturing".** These numbers come from bursts and from deadlines that we assumed. Use "470 against 135 at the peak, as an illustration".
- **"83 % fewer late jobs."** The number changes a lot between random draws, and our baseline queue is simple. Say "273 against 1,568 in this run".
- **"Making a GPU is 40 % of its lifetime CO2."** We did not check this number from DESIGN.md. Our own arithmetic for an H100 in Lulea (23 g CO2e/kWh, 5 years, PUE 1.1): 17 % at full load and 30 % at half load.
- **"GPUs are used 5 % of the time."** DESIGN.md has this number from a report about cloud Kubernetes clusters. We did not open the report. Open it before you put the number on a slide.
- **"All Nordic zones are clean."** In our numbers Malmo (SE4) has 117 g CO2e/kWh in the week, because of the fuel type `other`. See [DATA_NOTES.md](DATA_NOTES.md).
- **"Old cards are greener."** An old card needs more energy for the same work. It wins only on cheaper or cleaner power.
- **"Our AI optimises data centers."** The router is arithmetic and a search. Say what each part does.
- **A number for a whole year.** We tested one week. Do not multiply by 52.
- **"Online inference runs at once."** Its deadline is 1.5 times its runtime in the trace. On a faster card it has a little room.

## The video: 45 to 60 seconds

The text has about 155 words. Speak calmly, but do not stop between the scenes. The draft video needs 54 seconds for it. If you are at 55 seconds before scene 5, cut scene 5.

Before you start the recording: open the app. Do not change any input.

| Scene | Time | What you do on the screen | What you say |
|---|---|---|---|
| 1 | 0:00 | The tab "Savings" is open. Do nothing. | "GPUs sit idle, while new ones are built. Our router sends each compute job to a GPU that already exists, at the place and the hour where power is cheap and clean." |
| 2 | 0:11 | Scroll down to "The four strategies". | "We replayed one week: nine thousand real jobs, real prices and real grid carbon, on eight sites. Against running every job at once on its owner's cards, the router cuts the cost by 19 percent, and the CO2 by 33 percent." |
| 3 | 0:27 | Select the tab "Timeline". | "This is one site. Each row is one card. The orange jobs come from other sites, and they wait for cheap hours." |
| 4 | 0:35 | Select the tab "Cross-zone replay". | "And this is one real day. An old card in Lulea, against a new card in Frankfurt. The old card needs twice the energy. But its power is cheaper, so it wins, until the price turns." |
| 5 | 0:49 | Select the tab "What is real, what is assumed". | "The grid data and the jobs are real. The fleet is assumed. The app shows which is which." |

Check before you record: the app must show the same numbers as this table (the tiles on the tab "Savings"). If a number is different, change the text, not the app.

A draft of this video with a computer voice is in [video/demo_draft_computer_voice.mp4](video/demo_draft_computer_voice.mp4). How to record and where to put the video: see [SUBMISSION.md](SUBMISSION.md).

## The live demo: 2 minutes

The organisers pick some teams for a live demo on Saturday at 16:30. Use the same five scenes. Add these points:

- After scene 2, show the sentence about waiting below the tiles, and the table "What each part of the router does". Say: "Moving gives the CO2 cut. Waiting gives the money."
- After scene 3, change "Strategy" to "Operational baseline" for the same site. The cards are less busy, and no job comes from another site.
- After scene 4, change the old card to the V100 in Lulea. On 25 November it wins for 0 of 96 start times: an old card must be good enough, and its power cheap enough.
- At the end, open the tab "One job" and select "Random job". Read the sentence that says why the job ran there.

## Sources

- Rebase Grid API: https://grid.rebase.energy/docs/v1
- ENTSO-E Transparency Platform (name it as the source of the grid data): https://transparency.entsoe.eu
- Alibaba GPU cluster trace 2020: https://github.com/alibaba/clusterdata (folder `cluster-trace-gpu-v2020`, licence CC BY 4.0). Paper: Weng and others, "MLaaS in the Wild", NSDI 2022.
- Epoch AI hardware table: https://epoch.ai/data/ml_hardware.csv
- Titan GPU lifetime data: https://github.com/olcf/TitanGPULife
- The Titan paper (Ostrouchov and others, SC20): https://www.christian-engelmann.info/publications/ostrouchov20gpu.pdf
- NVIDIA HGX H100 product carbon footprint summary: https://images.nvidia.com/aem-dam/Solutions/documents/HGX-H100-PCF-Summary.pdf
- Emission factor for the fuel type `other` in Sweden: https://github.com/electricitymaps/electricitymaps-contrib
- Our own notes on the data: [DATA_NOTES.md](DATA_NOTES.md). Our assumptions: [PIVOT.md](PIVOT.md).

## What an independent check found

Two AI reviewers checked the results on 5 December. They did not write the code. One recomputed the numbers. The other tried to prove the saving wrong.

**Checked, and it holds:**

- One reviewer computed the energy, the CO2 and every cost part again with its own code, for all 36,184 placements. Its numbers match the placement table row by row.
- No hard rule is broken: memory, cards on one server, no card with two jobs at the same time, no start before arrival, jobs that must stay at home stay at home.
- The planner does not use values of the future (see the question above).
- All four strategies are costed with the same function and the real prices.

**Checked, and you must say it:**

- The saving is bought with waiting (see "The price is waiting").
- The cost saving depends on the cost of a move (see the table).
- The jobs with a home at the two rig sites (Oslo and Warsaw) are 21 % of the jobs and give about 70 % of the cost saving. The jobs with a home in Frankfurt and Warsaw give all of the CO2 saving. The jobs of the other six home sites get a little dirtier. These numbers are from the run of 03:00 UTC, which had the same placements.
- The week starts with an empty fleet. With a queue from the week before, the reviewer measured -16 % cost and -30 % CO2 for the same week. The same jobs on the prices of the two weeks before gave -30 % and -25 % cost.
- 10 % of the saving comes from jobs that run in the days after the week.
- Online inference pays a little more with our router than in the baseline. The saving comes from training, fine-tuning and batch jobs.

**Not checked by anyone:**

- The input data against a second source: the prices, the carbon intensity, the temperature and the carbon price.
- Another fleet layout, and a baseline that runs urgent jobs first.
- What happens when the runtime of a job is only an estimate.
- Clicks on every control of the app in a real browser, and the app on a small screen.
- The deck in Google Slides.
