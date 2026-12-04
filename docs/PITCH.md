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
| Lowest price | -41 % | -74 % | -35 % |
| Lowest carbon | -17 % | -89 % | -1 % |
| Ours: price, carbon and wear | -33 % | -80 % | -81 % |

**The message.** "Lowest carbon" sends the jobs to clean grids, but it does not see that the hardware there can be old and full. So its hardware wear is as high as with "always Frankfurt". Our router gives up a small part of the carbon saving (80 % in place of 89 %) and cuts the wear by 81 %.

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
- **"We reduce embodied carbon by a lot."** In our own numbers, the CO2 in worn hardware is small next to the CO2 of the electricity (160 kg against 10,042 kg for our strategy). The strong wear argument is the cost in EUR, not the CO2.
- **"Our AI optimises data centers."** The ranking is plain arithmetic. The two models are the carbon forecast and the wear model. Say what each part does.

## The video: 45 to 60 seconds

The text has about 130 words. Speak slowly. If you are at 60 seconds before the end, cut scene 5.

Before you start the recording: open the app, and select **Sun 22 Nov** in "Day of the job". Do not change the other inputs (50 kW, 4 hours).

| Scene | Time | What you do on the screen | What you say |
|---|---|---|---|
| 1 | 0:00 | The page "Pick a site" is open. Do nothing. | "Which data center is best for a compute job? People look at the price, and sometimes at the carbon. We add a third factor: hardware wear." |
| 2 | 0:10 | Move the mouse to the line "Run the job in Stockholm" and to the three numbers below it. | "Our tool compares five European sites with real day-ahead prices and a carbon forecast. For this job it says: Stockholm, at three at night. Cheaper and cleaner than Frankfurt, and with less wear." |
| 3 | 0:25 | Move the slider "Low hardware wear" to 0. The answer changes to Paris. | "Now I set wear to zero. The tool picks Paris: cheap, clean power, but old hardware that fails sooner." |
| 4 | 0:35 | Select the page "Replay of the last weeks". Point at the three blue bars. | "In a replay of four weeks of real grid data, our choice cut the electricity cost by 33 percent, the CO2 by 80 percent and the wear by 81 percent, against 'always Frankfurt'." |
| 5 | 0:50 | Select the page "About the data". | "The grid data is real. The sites and the jobs are a scenario. The app shows which is which." |

Check before you record: the app must show the same answers as this table (Stockholm, then Paris) and the same three numbers on the replay page. If a number is different, change the text, not the app.

How to record and where to put the video: see [SUBMISSION.md](SUBMISSION.md).

## The live demo: 2 minutes

The organisers pick some teams for a live demo on Saturday at 16:30. Use the same five scenes. Add these two points:

- After scene 3, move the slider back to 5. Then open "The day, hour by hour" and show the grey area: the tool picks the hour, not only the site.
- After that, open "How full is each site?" and set Stockholm to 95. The answer changes to Oslo: the tool does not send a job to a site that is full.
- After scene 4, show "Where the jobs ran": the strategy "Lowest carbon" sends half of the load to Paris. Our strategy sends it to Stockholm and Oslo.

## Sources

- Rebase Grid API: https://grid.rebase.energy/docs/v1
- ENTSO-E Transparency Platform (name it as the source of the grid data): https://transparency.entsoe.eu
- Titan GPU lifetime data: https://github.com/olcf/TitanGPULife
- NVIDIA HGX H100 product carbon footprint summary: https://images.nvidia.com/aem-dam/Solutions/documents/HGX-H100-PCF-Summary.pdf
- Dell server life cycle reports: https://www.delltechnologies.com/asset/en-us/products/servers/briefs-summaries/poweredge-r760-life-cycle-assessment.pdf and https://www.delltechnologies.com/asset/en-us/products/servers/technical-support/lca-poweredge-r6515-r7515-r6525-r7525.pdf
- Our own findings: `docs/research/` and `docs/DATA_NOTES.md`
