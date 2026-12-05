"""Who owns which job? Give each user of the job trace a home site (an ASSUMPTION).

The trace has users, but no sites. Our fleet is invented. So we must decide which site each user
"belongs to". The rule:
1. A user only gets a site where ALL of its jobs can run (enough cards in one server, enough memory,
   the right number format). An owner does not have jobs that its own hardware cannot run.
2. Each site gets work in proportion to what its hardware can do. We take the users from the largest
   to the smallest and give each one to the site that is the least loaded so far.

This rule makes the baseline STRONG: each owner can run its own jobs at home, and no owner has much
more work than its own cards can do. A weaker baseline would make our router look better.

Two users of the trace are very large. With equal sites, the rule cannot say which site gets them:
`first_site` decides it. The result depends on it (a large owner in a zone with dirty power gains
the most from the router). So src/schedule.py runs every choice of `first_site` and shows a typical one.
"""

import pandas as pd

from src.contracts import SPEED_COLUMN


def site_capacity(fleet: pd.DataFrame, specs: pd.DataFrame) -> pd.Series:
    """What each site can do in one hour, in H100-equivalent GPU-hours (training speed)."""
    return fleet["card_type"].map(specs.set_index("card_type")["speed_training"]).groupby(fleet["site"]).sum()


def jobs_fit_site(jobs: pd.DataFrame, fleet: pd.DataFrame, specs: pd.DataFrame) -> pd.DataFrame:
    """Return a True/False table [job, site]: can the job run on some server of the site?"""
    spec = specs.set_index("card_type")
    kinds = fleet[["site", "card_type", "n_gpus"]].drop_duplicates()
    fits = pd.DataFrame(False, index=jobs.index, columns=sorted(fleet["site"].unique()))
    for kind in kinds.itertuples(index=False):  # a loop over a few kinds of server, not over jobs
        card = spec.loc[kind.card_type]
        formats = card["precisions"].split()
        fits[kind.site] |= ((jobs["k_gpus"] <= kind.n_gpus) & (jobs["mem_gb"] <= card["mem_gb"])
                            & jobs["precision"].isin(formats))
    return fits


def balanced_homes(jobs: pd.DataFrame, users: pd.Series, fleet: pd.DataFrame, specs: pd.DataFrame,
                   first_site: int = 0) -> pd.Series:
    """Return the home site of each job. `users` is the user of each job (same index as `jobs`).

    All jobs of a user get the same site. A user whose jobs fit at no single site gets the site
    where most of its work fits. If two sites are equally loaded, the first one in the site order wins.
    The site order is the alphabet, started at site number `first_site`: so `first_site` says which site
    gets the largest user.
    """
    capacity = site_capacity(fleet, specs).sort_index()
    order = list(capacity.index[first_site:]) + list(capacity.index[:first_site])
    capacity = capacity[order]
    work = jobs["k_gpus"] * jobs["work_h100_h"]
    fits = jobs_fit_site(jobs, fleet, specs)
    all_fit = fits.groupby(users).all()[order]             # [user, site]: every job of the user fits
    work_that_fits = fits.mul(work, axis=0).groupby(users).sum()
    user_work = work.groupby(users).sum().sort_values(ascending=False, kind="stable")

    load = pd.Series(0.0, index=capacity.index)
    home = {}
    for user, amount in user_work.items():  # a loop over a few hundred users, largest first
        allowed = all_fit.columns[all_fit.loc[user].to_numpy()]
        if len(allowed) == 0:
            allowed = [work_that_fits.loc[user].idxmax()]
        fill = (load[allowed] + amount) / capacity[allowed]
        home[user] = fill.idxmin()
        load[home[user]] += amount
    return users.map(home).rename("home_site")


def load_share(jobs: pd.DataFrame, fleet: pd.DataFrame, specs: pd.DataFrame, hours: float) -> pd.Series:
    """Work of the jobs of each home site, as a share of what the site can do in `hours`."""
    work = (jobs["k_gpus"] * jobs["work_h100_h"]).groupby(jobs["home_site"]).sum()
    return (work / (site_capacity(fleet, specs) * hours)).fillna(0.0)


__all__ = ["SPEED_COLUMN", "balanced_homes", "jobs_fit_site", "load_share", "site_capacity"]
