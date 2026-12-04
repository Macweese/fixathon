# Pitch notes

A first draft, written by an AI session. The team must read it, change it and say it in its own words.

## What we hand in (task Q13)

From the Fixathon brief:

> Your submission should explain the problem, your proposed solution and what your prototype demonstrates, supported by a short video and relevant documentation or demo links.

| Question | Answer |
|---|---|
| What do we hand in? | An explanation (problem, solution, what the prototype shows), a short video, and links to the documentation or a demo |
| Which track? | Track 3: Rebase Energy |
| How long is the video? | **NOT KNOWN. Ask the organisers.** |
| When is the deadline? | **NOT KNOWN. Ask the organisers.** |
| Where do we hand it in? | **NOT KNOWN. Ask the organisers.** |

## The pitch in one minute

**The problem.** A company that rents compute power picks a data center by price. Some companies also look at the carbon of the electricity. Almost nobody looks at the third cost: hardware that runs hot and at full load fails sooner. A GPU that fails early is money lost, and its production already caused CO2.

**Our idea.** One tool that ranks data center sites for a compute job by three things together: the electricity price, the carbon of the electricity, and the wear of the hardware. The customer sets how important each one is.

**What the prototype shows.**

1. It reads real day-ahead prices and real generation data for five European zones (ENTSO-E, with the Rebase Grid API).
2. It forecasts the carbon intensity of the next day with a model that is 20 % to 40 % more accurate than a simple rule.
3. It has a hardware wear model that is learned from real failure data: 30,000 GPUs of the Titan supercomputer.
4. In a replay of four weeks, it compares four strategies on the same jobs.

**The result of the replay** (211 invented jobs, real grid data from 5 November to 3 December 2026, change against "always Frankfurt"):

| Strategy | Electricity cost | CO2 from electricity | Hardware wear |
|---|---|---|---|
| Lowest price | -41 % | -74 % | -24 % |
| Lowest carbon | -17 % | -89 % | +15 % |
| Ours: price, carbon and wear | -33 % | -80 % | -77 % |

**The message.** "Lowest carbon" sends the jobs to clean grids, but it does not see that the hardware there can be old and full. Our router gives up a small part of the carbon saving (80 % in place of 89 %) and cuts the wear by 77 %.

## What is real and what is an assumption

Show this table. Judges trust a team that knows the limits of its work.

| Input | Type | Source |
|---|---|---|
| Day-ahead prices | Real data | ENTSO-E Transparency Platform, read with the Rebase Grid API |
| Generation for each fuel | Real data | Same |
| Carbon intensity | Calculated from real data | Generation x emission factors (IPCC 2014). Imports are not counted. |
| Outside temperature | Real data | Open-Meteo |
| Carbon forecast | Model | LightGBM, tested on 30 days that it did not see |
| GPU failure rate by age and heat | Learned from real data | Titan GPU lifetimes, Oak Ridge National Laboratory |
| From a site to a heat level | Assumption | Our formula |
| PUE, hardware age and capacity of each site | Assumption | A scenario that we invented |
| Price of a GPU (25,000 EUR) | Assumption | |
| Embodied CO2 of a GPU (164 kg) | Published value | NVIDIA HGX H100 product carbon footprint: 1,312 kg for 8 GPUs |
| Customer jobs in the replay | Assumption | Invented, with a fixed random seed |

## Questions that a judge can ask

**"Your wear cost is larger than the electricity cost. Is that realistic?"**
It is a worst case. The Titan GPUs were weak hardware from 2012 with a known corrosion problem. The pattern is real: failures rise with age and heat. The size of the numbers is too high for modern hardware. One constant in the code scales it down.

**"Does your forecast matter?"**
Less than we expected. The forecast is 20 % to 40 % more accurate than the simple rule, but in the replay it changes the total CO2 by less than 1 %. The difference between the sites is much larger than the forecast error. The choice of the site matters more than the choice of the hour.

**"How do you know the temperature of a data center?"**
We do not know it. The Titan data has no temperature values. It has the position of each GPU in the cabinet, and the top positions are warmer. Our step from "outside temperature and load of a site" to "position in the cabinet" is an assumption.

**"Why do you ignore imports in the carbon intensity?"**
We count only the electricity that is made in the zone. This is a known limit. It makes a zone that imports a lot of clean or dirty power look different from the truth.

**"Are the site values real?"**
The places and the grid data are real. The PUE, the age of the hardware and the capacity are a scenario that we invented. A real operator would put in its own values.

## Do not say this

- **"Embodied carbon is 30 to 50 % of the emissions of a server."** We found no source for this as a general number. What we found in search results (we did not read the complete documents): Dell's life cycle reports say that the use phase is about 64 % to 71 % of the footprint for one server family, and about 87 % to 91 % for a newer model. So the part from production is about 10 % to 35 %, and it depends on how clean the electricity is. Open the source before you put a number on a slide.
- **"We reduce embodied carbon by a lot."** In our own numbers, the CO2 in worn hardware is small next to the CO2 of the electricity (132 kg against 10,066 kg for our strategy). The strong wear argument is the cost in EUR, not the CO2.
- **"Our AI optimises data centers."** The ranking is plain arithmetic. The two models are the carbon forecast and the wear model. Say what each part does.

## Plan for the video

1. The problem, in two sentences.
2. Open the app. Put in a job. Show the best site and the sentence that explains it.
3. Move the wear slider to zero. Show that the best site changes.
4. Show "What really happened": the forecast next to the real value.
5. Open the replay page. Show the three bars for our strategy.
6. Open "About the data". Say in one sentence what is real and what is an assumption.

## Sources

- Rebase Grid API: https://grid.rebase.energy/docs/v1
- ENTSO-E Transparency Platform (name it as the source of the grid data): https://transparency.entsoe.eu
- Titan GPU lifetime data: https://github.com/olcf/TitanGPULife
- NVIDIA HGX H100 product carbon footprint summary: https://images.nvidia.com/aem-dam/Solutions/documents/HGX-H100-PCF-Summary.pdf
- Dell server life cycle reports: https://www.delltechnologies.com/asset/en-us/products/servers/briefs-summaries/poweredge-r760-life-cycle-assessment.pdf and https://www.delltechnologies.com/asset/en-us/products/servers/technical-support/lca-poweredge-r6515-r7515-r6525-r7525.pdf
- Our own findings: `docs/research/` and `docs/DATA_NOTES.md`
