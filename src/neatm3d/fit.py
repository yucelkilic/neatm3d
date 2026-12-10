"""Least-squares NEATM fits to thermal flux densities, for a sphere or a convex mesh.

Free parameters are chosen among:
  scale : size factor applied to the mesh (for a sphere built with diameter D0, D = scale * D0)
  eta   : beaming factor
  pV    : geometric albedo (or tied to H through the area-equivalent diameter, see `fit`)
"""
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares

from .model import SOLAR_CONSTANT, albedo_from_H, sphere_geometry, thermal_flux

__all__ = ["Observation", "FitResult", "fit", "model_fluxes"]


@dataclass
class Observation:
    """One thermal flux density measurement with its geometry (directions in the body frame)."""
    wavelength_um: float
    flux_mJy: float
    flux_err_mJy: float
    r_au: float
    delta_au: float
    sun_dir: np.ndarray
    obs_dir: np.ndarray
    relative_emissivity: float = 1.0
    label: str = ""

    @classmethod
    def for_sphere(cls, wavelength_um, flux_mJy, flux_err_mJy, r_au, delta_au, phase_angle_deg, **kw):
        s, o = sphere_geometry(phase_angle_deg)
        return cls(wavelength_um, flux_mJy, flux_err_mJy, r_au, delta_au, s, o, **kw)


@dataclass
class FitResult:
    params: dict
    errors: dict
    chi2: float
    dof: int
    model_mJy: np.ndarray
    free: tuple
    success: bool
    message: str = ""
    extra: dict = field(default_factory=dict)

    @property
    def reduced_chi2(self):
        return self.chi2 / self.dof if self.dof > 0 else np.nan


def model_fluxes(observations, mesh, scale, eta, pV, eps=0.9, solar_constant=SOLAR_CONSTANT, q=None):
    """Model flux densities (mJy) for a list of Observation."""
    m = mesh.scaled(scale) if scale != 1.0 else mesh
    return np.array([thermal_flux(m, ob.sun_dir, ob.obs_dir, ob.r_au, ob.delta_au, ob.wavelength_um, pV, eta,
                                  eps, solar_constant, q, ob.relative_emissivity) for ob in observations])


def fit(observations, mesh, free=("eta",), init=None, H=None, D_H=None, eps=0.9, solar_constant=SOLAR_CONSTANT,
        q=None, bounds=None):
    """Fit NEATM parameters by least squares.

    Parameters
    ----------
    observations : list of Observation
    mesh : neatm3d.Mesh at scale 1
    free : subset of ("scale", "eta", "pV")
    init : dict of starting / fixed values (defaults: scale 1, eta 1.2, pV 0.05)
    H, D_H : if both are given, pV is tied to the size: pV = albedo_from_H(H, scale * D_H), where D_H is the
        area-equivalent diameter of the scale-1 mesh relevant to H (for a sphere, its diameter). pV must not
        then be in `free`.
    Errors are 1-sigma from the Jacobian (curvature) at the minimum.
    """
    p = {"scale": 1.0, "eta": 1.2, "pV": 0.05}
    p.update(init or {})
    tied = H is not None and D_H is not None
    if tied and "pV" in free:
        raise ValueError("pV cannot be free when tied to H")
    lim = {"scale": (0.05, 20.0), "eta": (0.2, 5.0), "pV": (0.005, 1.0)}
    lim.update(bounds or {})
    f = np.array([o.flux_mJy for o in observations])
    e = np.array([o.flux_err_mJy for o in observations])

    def unpack(x):
        q_ = dict(p)
        q_.update(dict(zip(free, x)))
        if tied:
            q_["pV"] = albedo_from_H(H, q_["scale"] * D_H)
        return q_

    def resid(x):
        q_ = unpack(x)
        return (model_fluxes(observations, mesh, q_["scale"], q_["eta"], q_["pV"], eps, solar_constant, q) - f) / e

    x0 = [p[k] for k in free]
    res = least_squares(resid, x0, bounds=([lim[k][0] for k in free], [lim[k][1] for k in free]),
                        x_scale="jac", xtol=1e-12, ftol=1e-12)
    best = unpack(res.x)
    try:
        cov = np.linalg.inv(res.jac.T @ res.jac)
        err = dict(zip(free, np.sqrt(np.diag(cov))))
    except np.linalg.LinAlgError:
        err = {k: np.nan for k in free}
    chi2 = float(np.sum(res.fun ** 2))
    model = model_fluxes(observations, mesh, best["scale"], best["eta"], best["pV"], eps, solar_constant, q)
    return FitResult(best, err, chi2, len(observations) - len(free), model, tuple(free), res.success, res.message)
