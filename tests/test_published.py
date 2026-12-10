"""Reproduce published spherical NEATM fits of the Centaur (54598) Bienor from the same flux densities.

Data: Duffard et al. 2014, A&A 564, A92, Table 3 (Spitzer-MIPS 24/71 um, Herschel-PACS 70/100/160 um, H = 7.57),
observing geometry from JPL Horizons (geocentric) at the observation mid-times
(Spitzer 2004-07-12 08:03 UTC; Herschel 2011-01-24 12:52 UTC).
Published results: Duffard et al. 2014: D = 198 +6/-7 km, pV = 4.3 +1.6/-1.2 %, eta = 1.58 +-0.07;
Lellouch et al. 2017, A&A 608, A45, Table 2: D = 199 +9/-12 km, pV = 4.1 +1.6/-1.2 %, eta = 1.58 +0.15/-0.11
(both: Brucker et al. 2009 phase integral; Lellouch et al. state eps_b = 0.9 or 0.95).
Published values are Monte Carlo medians; ours is the chi2 minimum, so agreement within 1 sigma is required.
"""
import numpy as np
import pytest

import neatm3d as nm

H = 7.57
DATA = [  # wavelength, flux, error (mJy), r, Delta (au), phase angle (deg)
    (24, 3.51, 0.11, 18.8157, 18.2898, 2.69),
    (71, 28.81, 4.77, 18.8157, 18.2898, 2.69),
    (70, 37.51, 1.42, 17.2162, 17.5501, 3.05),
    (100, 26.67, 1.36, 17.2162, 17.5501, 3.05),
    (160, 14.45, 4.92, 17.2162, 17.5501, 3.05),
]


@pytest.fixture(scope="module")
def result():
    obs = [nm.Observation.for_sphere(*row) for row in DATA]
    D0 = 200.0
    return nm.fit(obs, nm.sphere(D0, 5), free=("scale", "eta"), init={"scale": 0.9, "eta": 1.2}, H=H, D_H=D0,
                  eps=0.9), D0


def test_lellouch2017_within_1sigma(result):
    r, D0 = result
    D = r.params["scale"] * D0
    assert 199 - 12 <= D <= 199 + 9
    assert 0.041 - 0.012 <= r.params["pV"] <= 0.041 + 0.016
    assert 1.58 - 0.11 <= r.params["eta"] <= 1.58 + 0.15


def test_duffard2014_size_and_albedo_within_1sigma(result):
    r, D0 = result
    D = r.params["scale"] * D0
    assert 198 - 7 <= D <= 198 + 6
    assert 0.043 - 0.012 <= r.params["pV"] <= 0.043 + 0.016


# Lellouch et al. 2017, Sect. 3.4: elliptical NEATM with the Fernandez-Valenzuela et al. 2017 shape (b/a = 0.45,
# c/b = 0.79) and pole; free: shape scale and eta; pV fixed at 0.041. Sub-solar latitudes: Spitzer -29 deg,
# Herschel -49.5 deg. Result: a, b, c = 144, 65, 51 km (4 % uncertainties), eta = 1.24 +- 0.10.
# The rotational phase is not known at these epochs, so the flux is averaged over one rotation (observer offset
# from the Sun by the phase angle in longitude).
SUBSOLAR_LAT = [-29.0, -29.0, -49.5, -49.5, -49.5]


def _dir(lat, lon):
    la, lo = np.radians(lat), np.radians(lon)
    return np.array([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])


def test_lellouch2017_elliptical_within_1sigma():
    from scipy.optimize import least_squares
    m0 = nm.ellipsoid(1.0, 0.45, 0.45 * 0.79, 4)
    lons = np.arange(0.0, 180.0, 10.0)

    def model(p):
        m = m0.scaled(p[0])
        return np.array([np.mean([nm.thermal_flux(m, _dir(b, L), _dir(b, L + al), r, d, w, 0.041, p[1], eps=0.9)
                                  for L in lons]) for (w, f, e, r, d, al), b in zip(DATA, SUBSOLAR_LAT)])

    f = np.array([row[1] for row in DATA])
    e = np.array([row[2] for row in DATA])
    res = least_squares(lambda p: (model(p) - f) / e, [140.0, 1.3], x_scale="jac")
    a, eta = res.x
    assert 144 * 0.96 <= a <= 144 * 1.04                # 4 % quoted uncertainty
    assert 1.24 - 0.10 <= eta <= 1.24 + 0.10
