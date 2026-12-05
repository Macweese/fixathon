# Pitch notes

A first draft, written by an AI session. The team must read it, change it and say it in its own words.

## What we hand in (task Q13)

The complete rules and our plan for Saturday are in [SUBMISSION.md](SUBMISSION.md).

| Question | Answer |
|---|---|
| What do we hand in? | A Google Slides deck with six slides, a demo video with a voice, and a link to the prototype |
| Which track? | Track 3: Rebase Energy. The name of the deck is `TeamName_Energy_Track3`. |
| How long is the video? | 45 to 60 seconds |
| When is the deadline? | Saturday 5 December 2026, 16:00, Stockholm time. There are no extensions. |
| Where do we hand it in? | In a Google Form. The organisers give the link on 5 December. One person fills it in for the team. |

## The pitch in one minute

**The problem.** A company that rents compute power picks a data center by price. Some companies also look at the carbon of the electricity. Almost nobody looks at the third cost: the wear of the hardware. On the Titan supercomputer, GPU boards in the warm part of a cabinet failed much more often than boards next to the cool air. A GPU that fails early is money lost, and its production already caused CO2.

**Our idea.** One tool that ranks data center sites for a compute job by three things together: the electricity price, the carbon of the electricity, and the wear of the hardware. The customer sets how important each one is.

**What the prototype shows.**

1. It reads real day-ahead prices and real generation data for five European zones (ENTSO-E, with the Rebase Grid API).
2. It forecasts the carbon intensity of the next day with a model. The error of the model is 18 % to 37 % lower than the error of a simple rule.
3. It has a hardware wear model: a table of failure rates, counted from real failure data of 30,207 GPU boards of the Titan supercomputer.
4. In a replay of 29 days, it compares four strategies on the same jobs.

**The result of the replay** (232 invented jobs, real grid data from 4 November to 3 December 2026, change against "always Frankfurt"):

| Strategy | Electricity cost | CO2 from electricity | Hardware wear |
|---|---|---|---|
| Lowest price | -36 % | -72 % | +121 % |
| Lowest carbon | -24 % | -87 % | +80 % |
| Ours: price, carbon and wear | -30 % | -76 % | -45 % |

**The message.** A router that looks only at the price or only at the carbon fills the small clean sites first. Then it sends the other jobs to the next cheapest or the next cleanest site, and it does not see that the hardware there is old. So the hardware wear goes up: by 121 % and by 80 %. Our router gives up a part of the carbon saving (76 % in place of 87 %) and cuts the wear by 45 %.

If you add the electricity cost and the wear in EUR, only our router is below "always Frankfurt": -35 %. "Lowest price" is at +17 % and "lowest carbon" is at +10 %.

**Say this with the result.** It is a result of our scenario. The age of the hardware at each site is invented, and the failure rates are a bad case (see the first question below). The claim is the direction: a router that does not see the hardware can move the load to the wrong place. The claim is not the size of the numbers.

## What is real and what is an assumption

Show this table. Judges trust a team that knows the limits of its work.

| Input | Type | Source |
|---|---|---|
| Day-ahead prices | Real data | ENTSO-E Transparency Platform, read with the Rebase Grid API |
| Generation for each fuel | Real data | Same |
| Carbon intensity | Calculated from real data | Generation x emission factors (IPCC 2014; Electricity Maps for one fuel type in Sweden). Imports are not counted. |
| Outside temperature | Real data | Open-Meteo |
| Carbon forecast | Model | LightGBM, tested on 30 days that it did not see |
| GPU failure rate by age and heat | Counted from real data. A bad case. | Titan GPU lifetimes, Oak Ridge National Laboratory. The old boards had a part that corroded. |
| From a site to a heat level | Assumption | Our formula |
| PUE, hardware age and capacity of each site | Assumption | A scenario that we invented |
| Price of a GPU (25,000 EUR) | Assumption | |
| Embodied CO2 of a GPU (164 kg) | Published value | NVIDIA HGX H100 product carbon footprint: 1,312 kg for 8 GPUs |
| Customer jobs in the replay | Assumption | Invented, with a fixed random seed |

## Questions that a judge can ask

**"Your wear cost is larger than the electricity cost at the old sites. Is that realistic?"**
No. It is a bad case, and we say so. The failure rates come from one batch of boards in the Titan supercomputer. A part on these boards corroded. After about 3 years, many boards failed, and more in the warm places of the cabinets. The study says that this failure mode is specific to that batch. We use the data because it is public and large (100,000 GPU-years), and because it shows the effect of age and heat together. A real operator must put in its own failure rates. The tool reads them from one small table.

**"Do GPUs without that defect also fail more when they are old and hot?"**
The Titan data cannot answer this. The boards without the defect are less than 3.3 years old when the data ends. Up to that age they almost never failed. We did not find public failure data for older GPUs.

**"Does your forecast matter?"**
Less than we expected. The error of the forecast is 18 % to 37 % lower than the error of the simple rule. But in the replay, the better forecast changes the CO2 of the carbon strategy by only 1.5 %. The difference between the sites is much larger than the forecast error. The choice of the site matters more than the choice of the hour.

**"When do you make the plan, and what do you know at that time?"**
At 16:00 UTC on the day before. We measured when the day-ahead prices come to the Rebase Grid API: at 13:00 UTC they were there on 14 of 30 days, at 16:00 UTC on 28 of 30 days. The carbon forecast uses only generation data that is 3 hours old or older. One limit: our test uses the newest version of this data. With the parameter `as_of` of the API, we saw that the German data was not complete at 16:00 UTC on 2 of 5 days. A live system must check this.

**"Is 'always Frankfurt' a fair reference?"**
It is a simple one. It takes every job at once and has no capacity limit, so Frankfurt is above its capacity in 9 % of the hours. We tested a second version that waits until Frankfurt has room. The results change by 2 points or less.

**"How do you know the temperature of a data center?"**
We do not know it. The Titan data has no temperature values. It has the level of each GPU in the cabinet. The cooling air goes from the bottom to the top, so the top level is warmer. Our step from "load of a site and outside temperature" to "level in the cabinet" is an assumption.

**"Why do you ignore imports in the carbon intensity?"**
We count only the electricity that is made in the zone. This is a known limit. It makes a zone that imports a lot of clean or dirty power look different from the truth.

**"Are the site values real?"**
The places and the grid data are real. The PUE, the age of the hardware and the capacity are a scenario that we invented. A real operator would put in its own values.

## Do not say this

- **"Embodied carbon is 30 to 50 % of the emissions of a server."** We found no source for this as a general number. The share depends on the server, and on how clean the electricity is where it runs. What we found in search results (we did not read the complete documents): Dell's life cycle reports say that the use phase is about 64 % to 71 % of the footprint for one server family, and about 87 % to 91 % for a newer model. A reviewer agent said that other reports give a larger share for production, up to about 50 %. We did not check those reports. Open the source before you put a number on a slide.
- **"We reduce embodied carbon by a lot."** In our own numbers, the CO2 in worn hardware is small next to the CO2 of the electricity (68 kg against 14,174 kg for our strategy). The strong wear argument is the cost in EUR, not the CO2.
- **"Our AI optimises data centers."** The ranking is plain arithmetic. The machine learning model is the carbon forecast. The wear model is a table of failure rates that we counted from data. Say what each part does.
- **"GPUs fail after three years."** This is what one batch of Titan boards with a defect did. It is not a rule.
- **"Lowest carbon always raises the wear."** It did so in our scenario, because the clean sites were full and the next cleanest site had old hardware.

## The video: 45 to 60 seconds

The text has about 140 words. Speak calmly, but do not stop between the scenes. If you are at 60 seconds before the end, cut scene 5.

Before you start the recording: open the app, and select **Sun 22 Nov** in "Day of the job". Do not change the other inputs (50 kW, 4 hours).

| Scene | Time | What you do on the screen | What you say |
|---|---|---|---|
| 1 | 0:00 | The page "Pick a site" is open. Do nothing. | "Which data center is best for a compute job? People look at the price, and sometimes at the carbon. We add a third factor: hardware wear." |
| 2 | 0:10 | Move the mouse to the line "Run the job in Stockholm" and to the three numbers below it. | "Our tool compares five European sites with real day-ahead prices and a carbon forecast. For this job it says: Stockholm, at three at night. Cheaper and cleaner than Frankfurt, and with less wear." |
| 3 | 0:25 | Move the slider "Low hardware wear" to 0. The answer changes to Paris. | "Now I set wear to zero. The tool picks Paris: cheap, clean power, but in our scenario old hardware that fails sooner." |
| 4 | 0:35 | Select the page "Replay of the last weeks". Point at the bar "Lowest carbon" in the chart "Hardware wear". Then point at the three blue bars. | "We replayed 29 days of real grid data. A router that looks only at carbon raised the hardware wear by 80 percent. Ours cut the cost by 30 percent, the CO2 by 76 percent and the wear by 45 percent." |
| 5 | 0:52 | Select the page "About the data". | "The grid data is real. The sites and the jobs are a scenario. The app shows which is which." |

Check before you record: the app must show the same answers as this table (Stockholm, then Paris) and the same numbers on the replay page (+80 % for "Lowest carbon"; -30 %, -76 % and -45 % for the blue bars). If a number is different, change the text, not the app.

How to record and where to put the video: see [SUBMISSION.md](SUBMISSION.md).

## The live demo: 2 minutes

The organisers pick some teams for a live demo on Saturday at 16:30. Use the same five scenes. Add these three points:

- After scene 3, move the slider back to 5. Then open "The day, hour by hour" and show the grey area: the tool picks the hour, not only the site.
- After that, open "How full is each site?" and set Stockholm to 95. The answer changes to Oslo: the tool does not send a job to a site that is full.
- After scene 4, show "Where the jobs ran": the strategies "Lowest price" and "Lowest carbon" send about 18 % of the load to Paris, where the hardware is old in our scenario. Our strategy sends 4 % there.

## Sources

- Rebase Grid API: https://grid.rebase.energy/docs/v1
- ENTSO-E Transparency Platform (name it as the source of the grid data): https://transparency.entsoe.eu
- Titan GPU lifetime data: https://github.com/olcf/TitanGPULife
- The Titan paper (Ostrouchov and others, SC20): https://www.christian-engelmann.info/publications/ostrouchov20gpu.pdf
- Emission factor for the fuel type `other`: https://github.com/electricitymaps/electricitymaps-contrib
- NVIDIA HGX H100 product carbon footprint summary: https://images.nvidia.com/aem-dam/Solutions/documents/HGX-H100-PCF-Summary.pdf
- Dell server life cycle reports: https://www.delltechnologies.com/asset/en-us/products/servers/briefs-summaries/poweredge-r760-life-cycle-assessment.pdf and https://www.delltechnologies.com/asset/en-us/products/servers/technical-support/lca-poweredge-r6515-r7515-r6525-r7525.pdf
- Our own findings: `docs/research/` and `docs/DATA_NOTES.md`
