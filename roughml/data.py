"""Turning-process surface roughness: physics + synthetic shop-floor data.

The kinematic (theoretical) roughness of a turned surface with a round-nosed
tool is Ra_th = f^2 / (32 r). Real Ra deviates from it because of the
minimum-chip-thickness floor, built-up edge (BUE) at low cutting speed, flank
wear, and chatter on long, slender tool setups. The generator below combines
those effects with lognormal scatter to mimic measured shop data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MATERIALS = {
    # name: (BUE peak speed m/min, BUE width, BUE strength, roughness floor um, factor)
    "steel_1045": (60.0, 40.0, 1.2, 0.30, 1.00),
    "stainless_304": (50.0, 35.0, 1.6, 0.40, 1.15),
    "aluminum_6061": (110.0, 70.0, 2.0, 0.20, 0.90),
}
NOSE_RADII = (0.2, 0.4, 0.8, 1.2)
INPUT_COLUMNS = ["cutting_speed", "feed", "depth_of_cut", "nose_radius",
                 "flank_wear", "overhang_ratio", "coolant", "material"]


def theoretical_ra(feed_mm_rev, nose_radius_mm):
    """Kinematic Ra in micrometres."""
    return 1000.0 * np.asarray(feed_mm_rev) ** 2 / (32.0 * np.asarray(nose_radius_mm))


def true_ra(df: pd.DataFrame) -> np.ndarray:
    """Noise-free 'process' Ra (um) used to generate synthetic data."""
    vc, f, ap = df.cutting_speed.values, df.feed.values, df.depth_of_cut.values
    r, vb, ld = df.nose_radius.values, df.flank_wear.values, df.overhang_ratio.values
    cool = df.coolant.values.astype(float)
    p = np.array([MATERIALS[m] for m in df.material])
    v_bue, w_bue, s_bue, floor, mat = p.T

    ra = theoretical_ra(f, r) + floor
    ra *= 1 + s_bue * (1 - 0.5 * cool) * np.exp(-(((vc - v_bue) / w_bue) ** 2))
    ra *= 1 + 2.5 * vb + 8 * vb**2
    # Chatter: compliance grows with (L/D)^3; onset smoothed by a logistic.
    ra *= 1 + 1.5 / (1 + np.exp(-(ap * (ld / 4) ** 3 - 2.0) / 0.25))
    return ra * mat


def sample_conditions(n: int, rng: np.random.Generator) -> pd.DataFrame:
    return pd.DataFrame({
        "cutting_speed": rng.uniform(30, 350, n),
        "feed": rng.uniform(0.04, 0.40, n),
        "depth_of_cut": rng.uniform(0.2, 3.0, n),
        "nose_radius": rng.choice(NOSE_RADII, n),
        "flank_wear": rng.uniform(0.0, 0.30, n),
        "overhang_ratio": rng.uniform(2.0, 6.0, n),
        "coolant": rng.integers(0, 2, n),
        "material": rng.choice(list(MATERIALS), n),
    })


def generate(n: int = 2000, seed: int = 0, noise: float = 0.12) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = sample_conditions(n, rng)
    df["ra_um"] = true_ra(df) * rng.lognormal(0.0, noise, n)
    return df
