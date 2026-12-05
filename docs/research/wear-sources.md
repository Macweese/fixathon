# Sources for the wear model

Checked on 2026-12-04. Job L2 starts from this file.

How it was checked: the Titan data was downloaded and counted. The other sources were checked through search results and news reports, because the pages did not open at that time. No complete paper was read. Read the paper itself before you put a number on a slide.

Update on 2026-12-05: the complete text of the Titan paper was read later. The quotes from it, and what they mean for the wear model, are in [L2.md](L2.md).
The other papers in the table were still not read.

## What is checked

| Source | Claim | Result |
|---|---|---|
| [Titan GPU lifetimes](https://github.com/olcf/TitanGPULife) (Ostrouchov et al., SC20) | More than 100,000 GPU-years of failure history | **Confirmed from the data:** 30,207 GPUs, 100,889 GPU-years, 5,089 failed. |
| Titan | Reliability depends on heat and on job scheduling | **Confirmed in the abstract.** But heat is not measured: it comes from the position in the cabinet. The data has no temperature column. |
| Titan | Data and code are open | **Confirmed.** The repo has data, R code and Python code. It has no licence file. The README asks you to cite the paper. |
| [Delta A100/H100 study](https://arxiv.org/abs/2503.11901) (Cui et al., SC25) | 11.7 million GPU-hours in 2.5 years | **Confirmed for version 1 only.** The numbers and the title change between versions 1 and 4. Cite one version. |
| Delta | H100 memory errors are 3.2 times more frequent than A100 | **Confirmed.** The paper says: 3.2 times lower mean time between errors for memory errors, for each GPU. |
| Delta | Clusters need 5 to 20 % spare GPUs | **Depends on the version.** Versions 3 and 4 say 5 %. An older copy says 5 to 20 %. Not checked: is it a measurement or an estimate? |
| Meta Llama 3 report ([news](https://datacenterdynamics.com/en/news/meta-report-details-hundreds-of-gpu-and-hbm3-related-interruptions-to-llama-3-training-run), paper: arXiv 2407.21783) | 419 unexpected interruptions in 54 days on 16,384 H100 GPUs. 148 from GPUs, 72 from HBM3 memory. | **Confirmed by two news sources.** The paper itself was not opened. |

## What the sources do not show

1. **No source measures wear against temperature.** Titan gives the risk for each cabinet position. A formula with degrees in it is our assumption.
2. **Titan is old hardware.** The GPUs are from 2012. From 2016, most failures came from corrosion of one part on the board. This is a defect, not normal wear.
3. **The Meta numbers are interruptions of a training job.** They show that failures are frequent and expensive. They do not show that hardware gets old.
4. **Do not add EUR and kg CO2.** Keep them as two numbers, or convert CO2 with a carbon price that you state.

## The Backblaze hard drive data

We do not use it. It is real and open (one row for each drive and day since 2013, about 359,000 drives in 2026), but:

- It is about hard drives, not GPUs.
- Backblaze found no link between temperature and failure in 2014, with one drive model as a weak exception.
- It has no data on workload or power, so it cannot link a compute job to wear.

If you want it for a different purpose: https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data
