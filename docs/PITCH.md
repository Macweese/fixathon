# Pitch notes

The name of the project is **reGPU**: it reuses the GPUs that already exist.

A draft, written by an AI session. The team must read it, change it and say it in its own words.

The numbers on this page come from `saved_data/results.json` (made at 2026-12-05 05:35 UTC). The app shows the same numbers. The last section says what was checked, and what nobody checked.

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
2. It replays one week: 9,046 real jobs on an invented fleet of 256 GPUs at 8 sites, from Lulea to Warsaw. Every site has the same 32 cards. The mix of cards follows the real cluster that the jobs come from.
3. It compares four strategies on the same jobs: the usual way (each job at once, on its owner's cards), lowest price only, lowest carbon only, and ours.
4. It plans only with what is known when a job arrives: the published day-ahead prices and the grid carbon of the last day.
5. The app shows each decision: a timeline for each card, the savings, and a replay of one real day.

**The result** (9,046 jobs that arrive from 23 to 29 November 2026, carbon price 84.12 EUR/t, change against the baseline):

| Strategy | Cost (EUR) | Change | CO2 from electricity (kg) | Change | Energy (kWh) | Late jobs | Moved jobs |
|---|---|---|---|---|---|---|---|
| Baseline: at once, at home | 1,378 |  | 863 |  | 6,395 | 351 | 0 |
| Lowest price only | 1,134 | -18 % | 551 | -36 % | 5,965 | 26 | 7,271 |
| Lowest carbon only | 1,291 | -6 % | 281 | -67 % | 6,138 | 13 | 7,399 |
| **Ours: all costs together** | 1,020 | -26 % | 470 | -46 % | 5,850 | 17 | 2,844 |

The cost is the cost of the model: electricity 881 EUR + carbon price 40 EUR + wear 43 EUR + moving data 57 EUR for our router. The electricity part alone falls by 30 %.

**The message.**

- Our router cuts the cost by 26 % and the CO2 from electricity by 46 %, on the same jobs and the same cards.
- It needs two levers together. If jobs only wait for good hours at home, the cost changes by -13.7 % and the CO2 by -7.7 %. If jobs only move and never wait, the cost changes by +10.8 % and the CO2 by -5.4 %. Each lever alone gives little. A job must be free to move and free to wait.
- **The price is waiting.** With our router, a job that can wait starts a median of 18.2 hours after it arrives. In the baseline it is 0.0 hours. 67 % of all jobs start more than 12 hours after they arrive (baseline: 3 %). 17 jobs find no place that keeps our deadline rule (baseline: 351, in this run).
- "Lowest carbon only" has the lowest CO2 (281 kg). But its cost is only 6 % below the baseline, and it uses 5 % more energy than our router. So our router does not have the lowest CO2. It has the lowest cost, and no other strategy is better in cost and in CO2.
- The newest card is not always the best choice. Every site has new and old cards. When the new cards in a cheap zone are busy, the router must choose: an old card there, or a new card in a dear zone. The replay of one day shows this choice. On 25 November an A100 in Lulea needs 2.0 times the energy of an H100 in Frankfurt for the same job. But it is the cheaper choice for 86 of 96 start times, because power cost 95 EUR/MWh in Lulea and 245 EUR/MWh in Frankfurt in that week. The cheaper card changes 1 time on that day. Over the week the A100 and V100 cards do 30 % of the work with our router, and 27 % in the baseline.
- Fewer new GPUs (an illustration): at the peak of the week, the owners need 305 more GPUs if each one works alone, and 20 as one pool. 260 of the 305 are for the one site with the largest owner.

**Say this with the result.** "On one real week of prices and grid carbon, with real job sizes but an invented fleet and invented deadlines, our router lowers the cost of the model by 26 % and the CO2 from electricity by 46 %. Over five random draws of the job classes it is 18 to 33 % and 40 to 58 %. Over the 8 ways to place the large job owners it is 21 to 39 % and 40 to 71 %. It does this by moving work to cheap and clean zones, and by letting jobs wait inside their deadline. The cost number assumes that moving a job costs 2 cents."

The claim is the direction and the method. The claim is not the size of the numbers. The fleet is small: the saving is 358 EUR and 393 kg CO2 on 256 cards in one week.

## The fleet, and the saving at real size

**Every site is the same.** Each of the 8 sites is a data center with the same 32 cards: 8 H100, 8 A100, 12 V100, 2 RTX4090, 2 RTX3090. The building, the cooling and the grid fee are the same too. The sites differ only in their grid zone (price and carbon) and in the weather. So the saving does not come from the way we laid out the fleet.

**The mix of cards follows a real cluster.** Our jobs come from the Alibaba PAI cluster. Its machine table lists 6,742 GPUs. We counted the GPUs of each type, and gave each of our sites the same shares with cards of today:

| Group | Cards of the real cluster (2020) | Share there | Cards at each of our sites | Share |
|---|---|---|---|---|
| newest generation | V100M32, V100 | 28.4 % | 8 H100 | 25.0 % |
| one generation older | P100 | 23.7 % | 8 A100 | 25.0 % |
| older cards | MISC | 33.2 % | 12 V100 | 37.5 % |
| small cards | T4 | 14.7 % | 2 RTX4090 and 2 RTX3090 | 12.5 % |

The counts are real. The step from the card types of 2020 to the cards of today is our assumption. We found no public count of the cards in a fleet of today.

**The saving at real size (an estimate).** The real cluster has 6,742 GPUs. That is 26.3 times our fleet. Take 26 copies of our fleet with 26 copies of our jobs: the router saves about **9,400 EUR and 10 tonnes of CO2 in one week**. The app shows this number next to the measured one.

- It is a multiplication. We did not simulate a large fleet.
- It assumes the same mix of cards, the same prices and the same load as in our small fleet. Our fleet is 37 % busy.
- The real cluster was about 48 % busy in that week, counted by the GPU hours that its jobs asked for. Our jobs are 10 % of these GPU hours (see "Do not say this").
- We do not scale the week to a year, and we do not scale the number of GPUs that nobody needs to buy.

**Where the large owners sit.** Two owners of the trace have very many jobs. The sites are equal, so no rule says where these owners sit. We ran all 8 choices:

| Home site of the largest owner | Its own jobs fill | Cost | CO2 | Late jobs, baseline | Late jobs, ours |
|---|---|---|---|---|---|
| Frankfurt | 72 % | -32.0 % | -60.8 % | 351 | 28 |
| Helsinki | 72 % | -20.9 % | -41.7 % | 351 | 7 |
| Lulea (the run that we show) | 72 % | -26.0 % | -45.5 % | 351 | 17 |
| Malmo | 72 % | -33.3 % | -42.7 % | 351 | 23 |
| Oslo | 72 % | -31.7 % | -41.0 % | 351 | 24 |
| Stockholm | 72 % | -25.1 % | -39.7 % | 351 | 13 |
| Sundsvall | 72 % | -27.9 % | -66.1 % | 351 | 13 |
| Warsaw | 72 % | -38.7 % | -71.2 % | 351 | 17 |

The cost changes by -21 % to -39 % and the CO2 by -40 % to -71 %. We show the run that is closest to the mean of the 8 runs. It is a typical run, not the best one. At real size the range is 7,100 to 16,900 EUR and 9 to 32 tonnes of CO2 in one week.

## How strong is the result?

**The cost of moving a job is a placeholder, and the saving depends on it.** We have no source for it. The saving gets smaller when a move costs more:

| Cost of one move (EUR) | Our cost (EUR) | Cost against the baseline | CO2 against the baseline | Moved jobs |
|---|---|---|---|---|
| 0.02 | 1,020 | -26 % | -46 % | 2,844 |
| 0.05 | 1,053 | -24 % | -44 % | 1,772 |
| 0.10 | 1,096 | -20 % | -40 % | 1,132 |
| 0.20 | 1,160 | -16 % | -33 % | 642 |
| 0.50 | 1,254 | -9 % | -28 % | 309 |

So: lead with the CO2. Say the cost number with its condition. The router stays cheaper than the baseline in every step that we tested. The reason for the drop: the jobs are small. A typical job costs a few cents of electricity. So a dear move stops most moves: 309 jobs move at 0.50 EUR, against 2,844 at 0.02 EUR.

**Other random draws of the job classes** (the trace does not say which job is training and which is inference, so we draw it): the cost changes by -26.0 %, -33.0 %, -24.0 %, -27.5 %, -18.2 % and the CO2 by -45.5 %, -58.2 %, -42.9 %, -45.1 %, -40.1 %. The number of late jobs is not stable: ours 17, 318, 8, 16, 82, baseline 351, 382, 345, 345, 354. Say "17 against 351 in this run", not more.

**A higher carbon price:** at 2 times the price our cost is 1,058 EUR against 1,451 EUR. At 4 times it is 1,130 against 1,596 EUR.

**A much harsher wear model** (5 times the failure rate): 1,113 against 1,501 EUR. Our router stays the cheapest strategy.

**Perfect knowledge of the week:** the same scheduler would pay 956 EUR. That is 6.3 % less than our plan. A better forecast can add this much at most.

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
| Number of GPUs of each type in a real cluster | Real data | Machine table of the Alibaba trace: 6,742 GPUs |
| The fleet: sites, servers, cards, ages, values | Assumption | 8 equal sites with 32 cards each. The mix follows the real cluster. The step to the cards of today, the ages and the values are ours. |
| The saving at real size | Estimate | Our result times 26.3. Not simulated. |
| Class, deadline and home site of each job | Assumption | Our rules. The trace does not have them. |
| PUE, grid fees, idle power, GPU temperature | Assumption | The same defaults for every site |
| Scale of the failure curve | Assumption | The Titan fit, read as full-load hours |
| Cost of a restart, a start and a move | Assumption | Placeholders with no source |
| Runtime of a job | Assumption | The scheduler knows it exactly when the job arrives. A real one has an estimate. |

## Questions that a judge can ask

**"Waiting is free in your model. Is the saving real?"**
The cost saving comes from waiting, and we say so. A job that can wait starts a median of 18 hours after it arrives, inside its 24-hour deadline. A pool that never waits does not save money in our test (+10.8 % cost), and it cuts the CO2 only a little (-5.4 %). An owner sets the deadline of each job. A job with no room to wait runs at once.

**"You invented the fleet. Did you build it so that moving pays?"**
No. Every site has the same 32 cards, the same building and the same grid fee. The mix of cards follows the real cluster of the job trace. The sites differ only in the price and the carbon of their zone, and in the weather. Our first fleet had old cards in the cheap north and new cards in the dear south. That fleet helped the router, so we replaced it.

**"Where does the number for the large fleet come from?"**
The cluster that our jobs come from has 6,742 GPUs. We counted them in the machine table of the trace. Our fleet has 256 cards, so we multiply our result by 26.3. It is an estimate for a fleet of that size that is as busy as ours. We did not simulate it, and we did not multiply by 52 weeks.

**"Who decides where the job owners sit?"**
We do: the trace has no sites. Two owners are very large, and their place changes the result. We ran all 8 choices. The CO2 falls by 40 to 71 % and the cost by 21 to 39 %. We show a typical run.

**"Is the baseline fair?"**
It is simple: each job queues for its owner's cards, first come, first served. A real operator may run urgent jobs first, so fewer of its jobs would be late. Against an owner who already waits for good hours at home, our router still saves: that owner is at -13.7 % cost and -7.7 % CO2 against the baseline.

**"Where is the AI?"**
The router is optimisation and statistics. It is not a neural network. The statistics: a failure curve that we fitted to the Titan data. We also built a machine learning forecast of the grid carbon (LightGBM) for our first design, but the router does not use it: planning with published prices and the carbon of the last day costs 6.3 % more than perfect knowledge. A forecast can win back this much at most. AI coding agents wrote much of the code. A person merged each change.

**"Do you look into the future?"**
No. When a job arrives, the scheduler knows the day-ahead prices that are published at that time. The next day is known from 16:00 UTC. After that it expects the prices of the last known day again. For the grid carbon it uses the last 24 hours that it knows. A reviewer added 1,000 to every later price and carbon value, for 8 arrival times. The plan did not change. (This check ran on our first fleet. The code of the planner is the same.) Two things it does know: the exact runtime of the job, and the temperature.

**"Why does an old card win at all? It needs more energy."**
Every site has new and old cards, and the new cards go first. An old card wins only when the new cards in its zone are busy and the power there is cheap enough. In our week, power in Lulea cost 95 EUR/MWh on average and in Frankfurt 245 EUR/MWh. An A100 in Lulea was the cheaper choice for 82 % of all start times of the week. The older V100 in Lulea was cheaper for 21 % of them.

**"Are these prices real? They are very high."**
They are the values of our source for that week. The week is dear: in Lulea the mean price was 95 EUR/MWh in the week and 50 EUR/MWh over the 30 days of our data. We did not check the prices against a second source.

**"Is the wear cost real?"**
The shape of the failure curve is fitted to real failures of 30,207 GPU boards (Titan). These boards had a defect, so it is a bad case. The scale and the value of each card are assumptions. Wear is small in the result: 43 EUR of 1,020 EUR. With a model that is 5 times harsher, our router still wins. A real operator puts in its own sensor data here. This is condition monitoring for a GPU fleet.

**"What does it cost to move a job?"**
We do not know. We use 0.02 EUR and 30 minutes for each move. The table above shows what happens when it costs more. Large data sets would also limit how far a job can move.

**"963 new GPUs for a fleet of 256? That cannot be right."**
It is the sum of eight peaks: each owner alone buys for its own worst 15 minutes, and the peaks are at different times. One site has a very large owner, and that site alone needs 285 of them. It is an illustration of bursts, not a forecast. The careful number: owners that already let jobs wait need 305 more cards alone and 20 as one pool.

**"Why do you ignore imports in the carbon intensity?"**
We count only the electricity that is made in the zone. This is a known limit.

**"Does cheaper compute not lead to more compute?"**
Yes, it can. This rebound effect is not in our model.

## Do not say this

- **"We save 943 GPUs" or "155 tonnes of CO2 from manufacturing".** These numbers come from bursts and from deadlines that we assumed. Use "305 against 20 at the peak, as an illustration".
- **"95 % fewer late jobs."** The number changes a lot between random draws, and our baseline queue is simple. Say "17 against 351 in this run".
- **"Making a GPU is 40 % of its lifetime CO2."** We did not check this number from DESIGN.md. Our own arithmetic for an H100 in Lulea (23 g CO2e/kWh, 5 years, PUE 1.1): 17 % at full load and 30 % at half load.
- **"GPUs are used 5 % of the time."** DESIGN.md has this number from a report about cloud Kubernetes clusters. We did not open the report. Open it before you put the number on a slide.
- **"All Nordic zones are clean."** In our numbers Malmo (SE4) has 117 g CO2e/kWh in the week, because of the fuel type `other`. See [DATA_NOTES.md](DATA_NOTES.md).
- **"Old cards are greener."** An old card needs more energy for the same work. It wins only on cheaper or cleaner power.
- **"Our AI optimises data centers."** The router is arithmetic and a search. Say what each part does.
- **A number for a whole year.** We tested one week. Do not multiply by 52.
- **"We save 9,400 EUR in a real cluster."** Say "about", and say "estimate". It is our week times 26.3. Nobody simulated a fleet of that size. And it is not the saving of the Alibaba cluster: that cluster ran more work than our jobs. Our jobs are 10 % of the GPU hours of its week.
- **"Real data centers have this mix of cards."** The mix is the mix of one cluster in 2020. The step to the cards of today is our assumption.
- **"Every owner saves."** The jobs with a home in Lulea and Sundsvall cost more with the router (see the last section).
- **"Online inference runs at once."** Its deadline is 1.5 times its runtime in the trace. On a faster card it has a little room.

## The video: 45 to 60 seconds

The text has about 150 words. Speak at a steady pace, and do not stop between the scenes. The draft video needs 57 seconds for it. The computer voice of the draft speaks 6 % faster than its normal speed. If you are at 52 seconds before scene 6, cut scene 6.

Before you start the recording: open the app. Do not change any input.

| Scene | Time | What you do on the screen | What you say |
|---|---|---|---|
| 1 | 0:00 | The tab "Savings" is open. Do nothing. | "GPUs sit idle, while new ones are built. Our router sends each compute job to an idle GPU, where and when power is cheap and clean." |
| 2 | 0:10 | Scroll down to "The four strategies". | "We replayed one week: nine thousand real jobs, real prices and real grid carbon, on eight equal sites. Against running every job at once, at home, the router cuts cost by 26 percent, and CO2 by 46 percent." |
| 3 | 0:24 | Scroll up to the box "Scaled to a real cluster". | "At the size of the real cluster behind these jobs, that is about 9 thousand euros and 10 tonnes of CO2 a week. An estimate." |
| 4 | 0:33 | Select the tab "Timeline". | "This is one site, Lulea. Each row is one card. The orange jobs come from other sites, where power costs more." |
| 5 | 0:41 | Select the tab "Cross-zone replay". | "One real day. An old card in Lulea, against a new card in Frankfurt. The old card needs twice the energy, but its power is cheaper. So it wins, until the price turns." |
| 6 | 0:53 | Select the tab "What is real, what is assumed". | "The grid data and the jobs are real. The fleet is assumed." |

Check before you record: the app must show the same numbers as this table (the tiles on the tab "Savings", and the box "Scaled to a real cluster"). If a number is different, change the text, not the app.

A draft of this video with a computer voice is in [video/demo_draft_computer_voice.mp4](video/demo_draft_computer_voice.mp4). How to record and where to put the video: see [SUBMISSION.md](SUBMISSION.md).

## The live demo: 2 minutes

The organisers pick some teams for a live demo on Saturday at 16:30. Use the same six scenes. Add these points:

- After the result, show the sentence about waiting below the tiles, and the table "What each part of the router does". Say: "It needs both. A job must be free to move and free to wait."
- After the result, show the table "Where the large owners sit". Say: "We placed the large job owners in 8 ways. This page shows a typical one, not the best one."
- After the timeline, change "Strategy" to "Operational baseline" for the same site. No job comes from another site.
- A judge can ask about the timeline: "The price in Lulea is above 300 EUR/MWh on Thursday. Why do the cards still run?" Two reasons. Power was dear in every zone on that day (263 to 304 EUR/MWh on average), and Lulea was still one of the cheapest. And 94 of the 105 jobs that run in Lulea in these hours arrived before the prices of that day were published.
- After the replay, change the old card to the V100 in Lulea. On 25 November it wins for 0 of 96 start times: an old card must be good enough, and its power cheap enough.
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

## What was checked

Two AI reviewers checked the results of our first fleet on 5 December. They did not write the code. One recomputed the numbers. The other tried to prove the saving wrong. After that we changed the fleet: every site has the same cards now. We ran a part of the checks again. This section says which.

**Checked again on the new fleet, and it holds:**

- A program that does not use our cost code computed the energy, the CO2 and every cost part again, for all 36,184 placements. Its numbers match the placement table row by row.
- No hard rule is broken: memory, number format, cards on one server, no card with two jobs at the same time, no start before arrival, jobs that must stay at home stay at home.
- The totals in the result file are the sums of the placement table.

**Checked again on the new fleet, and you must say it:**

- The saving is bought with waiting (see "The price is waiting").
- The saving depends on the cost of a move (see the table).
- **Not every owner saves.** The jobs of 2 of the 8 home sites cost more with the router: Lulea (+55 %) and Sundsvall (+25 %). These are the zones with the cheapest power. Jobs of other owners take the cheap hours on the cards there. In Lulea there is a second reason. The largest owner has its home there, and the site is too small for its jobs: in the baseline 268 of the 553 jobs with a home in Lulea are late. The router runs 272 of them at other sites, where power costs more, and 4 are late. So the router lowers the total cost, but it does not share the saving. A real pool needs a rule for this.
- Online inference pays +11 % with our router. The saving comes from training, fine-tuning and batch jobs.
- 752 jobs of our router end after the week (baseline: 212). We count their cost, with the prices of the days after the week.

**Checked on the first fleet only.** The code of the planner is the same, but the numbers below are not numbers of the new fleet:

- The planner does not use values of the future. A reviewer added 1,000 to every later price and carbon value, for 8 arrival times. The plan did not change.
- The week starts with an empty fleet. With a queue from the week before, the saving was a little smaller (first fleet: -16 % cost in place of -19 %).
- The same jobs on the prices of the two weeks before gave a larger cost saving and a smaller CO2 saving than our week.

**Not checked by anyone:**

- The input data against a second source: the prices, the carbon intensity, the temperature and the carbon price.
- A fleet where the sites do not have the same cards, and a baseline that runs urgent jobs first.
- What happens when the runtime of a job is only an estimate.
- A simulation of a fleet with 6,742 GPUs. The number for that size is a multiplication.
- Clicks on every control of the app in a real browser, and the app on a small screen.
- The deck in Google Slides.
