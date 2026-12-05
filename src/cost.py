"""The cost of running one job on some cards, at one site, from one start time (J in docs/DESIGN.md).

    J = electricity + carbon + wear + move        (all in EUR)

    wear        = sum over the k cards of (added hazard x loss if the card fails) + cost of one start

    electricity = sum over slots of  E_t x (spot + adder) / 1000
    carbon      = sum over slots of  E_t x carbon price x CI x 1e-6
    E_t         = extra power of the job (kW) x PUE(outside temperature) x hours in the slot

Units: spot and adder in EUR/MWh, CI in g CO2e/kWh, carbon price in EUR/t, power in kW, energy in kWh.

This file has two things:
- `site_slot_rates`: the cost of 1 kWh of IT load for every site and slot. The scheduler builds on it.
- `cost`: the slow and clear version for ONE placement. The tests check the scheduler against it.
"""

import numpy as np
import pandas as pd

from src.contracts import (
    DEFAULT_PARAMS,
    G_TO_KG,
    KG_TO_T,
    MWH_TO_KWH,
    SLOT_H,
    SLOT_MINUTES,
    SPEED_COLUMN,
    Params,
    duration_h,
    gpu_temp_c,
    has_free_cooling,
)
from src.pue import pue_site
from src.wear_cost import added_hazard, aging_factor, wear_eur, weibull_beta, weibull_eta_flh

SLOT = pd.Timedelta(minutes=SLOT_MINUTES)


def weibull(params: Params) -> tuple[float, float]:
    """Return (eta, beta) of the wear model: the values in `params`, or else the fitted ones."""
    return weibull_eta_flh(params), weibull_beta(params)


def job_power_kw(k_gpus, n_gpus, active_kw, idle_kw, host_idle_kw, host_active_kw, server_was_off=False):
    """Return dP: the power that a job ADDS to its server, in kW (numbers or arrays).

    dP = k x (P_active - P_idle)                 the k cards go from idle to busy
       + k / N x (P_host_active - P_host_idle)   the job's share of the rest of the server
       + [server was off] x F                    F = P_host_idle + N x P_idle: the power to keep the server awake
    Simplification: the job that wakes a server pays all of F.
    """
    cards = k_gpus * (active_kw - idle_kw)
    host = k_gpus / n_gpus * (host_active_kw - host_idle_kw)
    wake = np.where(server_was_off, host_idle_kw + n_gpus * idle_kw, 0.0)
    return cards + host + wake


def slot_arrays(slots: pd.DataFrame) -> dict:
    """Turn the slot table into arrays with one row for each zone and one column for each slot."""
    wide = slots.pivot(index="zone", columns="ts", values=["spot_eur_mwh", "ci_g_kwh", "temp_c"])
    times = wide["spot_eur_mwh"].columns
    if wide.isna().any().any() or not (times[1:] - times[:-1] == SLOT).all():
        raise ValueError("The slot table has gaps or empty values.")
    return {
        "ts0": times[0],
        "zones": list(wide.index),
        "spot": wide["spot_eur_mwh"].to_numpy(float),
        "ci": wide["ci_g_kwh"].to_numpy(float),
        "temp": wide["temp_c"].to_numpy(float),
    }


def site_slot_rates(sites: pd.DataFrame, slots: pd.DataFrame, params: Params = DEFAULT_PARAMS) -> dict:
    """Return what 1 kWh of IT load costs at each site in each slot. Arrays are [site, slot].

    pue     kWh at the meter for 1 kWh of IT load
    elec    EUR:      PUE x (spot + adder) / 1000
    co2     kg CO2e:  PUE x CI / 1000
    carbon  EUR:      co2 / 1000 x carbon price          (= PUE x carbon price x CI x 1e-6)
    af      aging factor of a busy GPU (1 = one hour of work ages the card by one hour)
    The result also has the zone arrays `spot`, `ci`, `temp`, the first slot `ts0` and `site_zone`.
    """
    grid = slot_arrays(slots)
    site_zone = np.array([grid["zones"].index(zone) for zone in sites["zone"]])
    temp = grid["temp"][site_zone]
    pue_free = sites["pue_free"].to_numpy(float)[:, None]
    pue_mech = sites["pue_mech"].to_numpy(float)[:, None]
    adder = sites["adder_eur_mwh"].to_numpy(float)[:, None]

    pue = pue_site(pue_free, pue_mech, temp)
    elec = pue * (grid["spot"][site_zone] + adder) / MWH_TO_KWH
    co2 = pue * grid["ci"][site_zone] * G_TO_KG
    carbon = co2 * KG_TO_T * params.carbon_price_eur_t
    af = aging_factor(gpu_temp_c(temp, has_free_cooling(pue_free, pue_mech)), params)
    return {**grid, "site_zone": site_zone, "adder": adder[:, 0], "pue": pue, "elec": elec, "co2": co2,
            "carbon": carbon, "af": af}


def cost(job, cards: pd.DataFrame, start_ts: pd.Timestamp, sites: pd.DataFrame, specs: pd.DataFrame,
         slots: pd.DataFrame, params: Params = DEFAULT_PARAMS, server_was_off: bool = False) -> dict:
    """Return the cost of ONE placement, slot by slot. Slow and clear: use it to check, not to search.

    `job` is one row of the job table. `cards` are its k rows of the fleet table (one server).
    """
    site = sites[sites["site"] == cards["site"].iloc[0]].iloc[0]
    spec = specs[specs["card_type"] == cards["card_type"].iloc[0]].iloc[0]
    zone = slots[slots["zone"] == site["zone"]].set_index("ts").sort_index()

    # The slots that the job touches, and the hours it runs in each of them. The last slot can be partial.
    hours_total = float(duration_h(job["work_h100_h"], spec[SPEED_COLUMN[job["job_class"]]]))
    n_slots = int(np.ceil(hours_total / SLOT_H - 1e-9))
    hours = np.full(n_slots, SLOT_H)
    hours[-1] = hours_total - SLOT_H * (n_slots - 1)
    window = zone.loc[start_ts : start_ts + SLOT * (n_slots - 1)]
    if len(window) != n_slots:
        raise ValueError("The job does not fit in the slot table.")
    spot, ci, temp = (window[c].to_numpy(float) for c in ("spot_eur_mwh", "ci_g_kwh", "temp_c"))

    first = cards.iloc[0]
    power_kw = float(job_power_kw(job["k_gpus"], first["n_gpus"], spec["active_kw"], spec["idle_kw"],
                                  first["host_idle_kw"], first["host_active_kw"], server_was_off))
    energy_kwh = power_kw * pue_site(site["pue_free"], site["pue_mech"], temp) * hours  # E_t, at the meter
    elec_eur = float(np.sum(energy_kwh * (spot + site["adder_eur_mwh"]) / MWH_TO_KWH))
    co2_kg = float(np.sum(energy_kwh * ci * G_TO_KG))
    carbon_eur = co2_kg * KG_TO_T * params.carbon_price_eur_t

    # Wear: a hot hour ages a card by more than one hour. Each card has its own age and value.
    theta = gpu_temp_c(temp, has_free_cooling(site["pue_free"], site["pue_mech"]))
    aged_hours = float(np.sum(aging_factor(theta, params) * hours))
    eta, beta = weibull(params)
    hazard = added_hazard(cards["age_flh"].to_numpy(float), aged_hours, eta, beta)
    wear = float(np.sum(wear_eur(hazard, cards["value_eur"].to_numpy(float), spec["embodied_kg"], params)))
    wear += params.cycle_eur  # the job runs in one block: one start

    move_eur = params.move_eur if site["site"] != job["home_site"] else 0.0
    return {
        "end_ts": start_ts + pd.Timedelta(hours=hours_total),
        "energy_kwh": float(energy_kwh.sum()),
        "co2_kg": co2_kg,
        "elec_eur": elec_eur,
        "carbon_eur": carbon_eur,
        "wear_eur": wear,
        "move_eur": move_eur,
        "total_eur": elec_eur + carbon_eur + wear + move_eur,
    }
