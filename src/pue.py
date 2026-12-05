"""Cooling model: how much extra electricity a site uses for each kWh of IT load.

PUE = (total electricity) / (IT electricity). A PUE of 1.3 means 30 % extra, mostly for cooling.

`pue_site` is the model of docs/DESIGN.md. Below 8 C a site cools with outside air (its PUE is
`pue_free`). Above 18 C it cools with machines (`pue_mech`). Between them the PUE is a straight line.
The two limits come from one operator (pue.online.net). The PUE values of a site are ASSUMPTIONS.

`pue` is the model of the old design. It goes away with src/rank.py.
"""

import numpy as np

FREE_BELOW_C = 8.0    # full free cooling below this outside temperature
MECH_ABOVE_C = 18.0   # full mechanical cooling above this outside temperature


def pue_site(pue_free, pue_mech, temp_c):
    """Return the PUE of a site for an outside temperature in deg C (numbers or arrays)."""
    share_mech = np.clip((np.asarray(temp_c, dtype=float) - FREE_BELOW_C) / (MECH_ABOVE_C - FREE_BELOW_C), 0, 1)
    return np.asarray(pue_free, dtype=float) + share_mech * (np.asarray(pue_mech, dtype=float) - pue_free)


# --- The old design ---------------------------------------------------------------------------
FREE_COOLING_C = 18.0  # assumption: outside air is cold enough below this temperature
PUE_PER_DEG = 0.01     # assumption: PUE rises by 0.01 for each degree above it


def pue(base_pue, temp_c):
    """Old design: return the PUE for a base value and an outside temperature (numbers or arrays)."""
    return base_pue + PUE_PER_DEG * np.clip(np.asarray(temp_c, dtype=float) - FREE_COOLING_C, 0, None)
