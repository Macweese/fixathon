"""Cooling model: how much extra electricity a data center uses for each kWh of IT load.

PUE = (total electricity) / (IT electricity). A PUE of 1.3 means 30 % extra, mostly for cooling.

ASSUMPTION: this is a simple model that we invented. Below FREE_COOLING_C the site cools with
outside air and the PUE is the base value. Above it, the PUE rises in a straight line.
"""

import numpy as np

FREE_COOLING_C = 18.0  # assumption: outside air is cold enough below this temperature
PUE_PER_DEG = 0.01     # assumption: PUE rises by 0.01 for each degree above it


def pue(base_pue, temp_c):
    """Return the PUE for a base value and an outside temperature (numbers or arrays)."""
    return base_pue + PUE_PER_DEG * np.clip(np.asarray(temp_c, dtype=float) - FREE_COOLING_C, 0, None)
