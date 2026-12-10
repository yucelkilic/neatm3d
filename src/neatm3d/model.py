"""NEATM (Harris 1998) on a convex shape model, and an independent spherical NEATM used as a reference.

Temperature of a facet with solar zenith cosine mu0 > 0:

    T = T_ss * mu0**(1/4),   T_ss = [S (1 - A) / (eta eps_b sigma r^2)]**(1/4),   A = q p_V

and zero on the night side. The flux density seen by the observer is

    F_nu = sum_facets eps_lambda B_nu(T) A_facet mu / Delta^2,   mu = n . o > 0,

with eps_lambda = eps_b * relative_emissivity. Units: km for sizes, au for distances, micron for wavelengths,
mJy for flux densities.
"""
import numpy as np

__all__ = ["SOLAR_CONSTANT", "q_brucker", "diameter_from_H", "albedo_from_H", "subsolar_temperature", "planck_nu",
           "thermal_flux", "spherical_neatm_flux", "sphere_geometry"]

H_PLANCK = 6.62607015e-34
C_LIGHT = 2.99792458e8
K_BOLTZ = 1.380649e-23
SIGMA_SB = 5.670374419e-8
AU_M = 1.495978707e11
SOLAR_CONSTANT = 1361.0          # W m^-2 at 1 au (IAU 2015 B3 nominal value)
JY = 1e-26


def q_brucker(pV):
    """Phase integral q = 0.336 p_V + 0.479 (Brucker et al. 2009), as used for TNOs and Centaurs."""
    return 0.336 * np.asarray(pV) + 0.479


def diameter_from_H(H, pV):
    """Equivalent diameter (km) from absolute magnitude and geometric albedo: D = 1329 / sqrt(p_V) 10^(-H/5)."""
    return 1329.0 / np.sqrt(pV) * 10.0 ** (-H / 5.0)


def albedo_from_H(H, D):
    """Geometric albedo from absolute magnitude and equivalent diameter (km)."""
    return (1329.0 / D * 10.0 ** (-H / 5.0)) ** 2


def subsolar_temperature(r_au, pV, eta, eps=0.9, solar_constant=SOLAR_CONSTANT, q=None):
    """Sub-solar temperature (K) of NEATM."""
    q = q_brucker(pV) if q is None else q
    return (solar_constant * (1.0 - q * pV) / (eta * eps * SIGMA_SB * r_au ** 2)) ** 0.25


def planck_nu(wavelength_um, T):
    """Planck function B_nu (W m^-2 Hz^-1 sr^-1); zero where T <= 0."""
    lam = np.asarray(wavelength_um, float) * 1e-6
    T = np.asarray(T, float)
    out = np.zeros(np.broadcast(lam, T).shape)
    lam_b, T_b = np.broadcast_arrays(lam, T)
    ok = T_b > 0
    x = H_PLANCK * C_LIGHT / (lam_b[ok] * K_BOLTZ * T_b[ok])
    with np.errstate(over="ignore"):
        out[ok] = 2.0 * H_PLANCK * C_LIGHT / lam_b[ok] ** 3 / np.expm1(x)
    return out


def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def thermal_flux(mesh, sun_dir, obs_dir, r_au, delta_au, wavelength_um, pV, eta, eps=0.9,
                 solar_constant=SOLAR_CONSTANT, q=None, relative_emissivity=1.0):
    """NEATM flux density (mJy) of a convex mesh.

    Parameters
    ----------
    mesh : neatm3d.Mesh (km)
    sun_dir, obs_dir : unit vectors from the body towards the Sun and the observer, in the body frame
    r_au, delta_au : heliocentric and observer distances (au)
    wavelength_um : scalar or array (micron)
    relative_emissivity : eps_lambda / eps_b (scalar or array matching wavelength_um)
    """
    s, o = _unit(sun_dir), _unit(obs_dir)
    n, a = mesh.normals, mesh.areas * 1e6                       # m^2
    mu0, mu = n @ s, n @ o
    seen = (mu > 0) & (mu0 > 0)
    T = subsolar_temperature(r_au, pV, eta, eps, solar_constant, q) * mu0[seen] ** 0.25
    w = a[seen] * mu[seen]
    lam = np.atleast_1d(np.asarray(wavelength_um, float))
    B = planck_nu(lam[:, None], T[None, :])
    f = eps * np.atleast_1d(relative_emissivity) * (B @ w) / (delta_au * AU_M) ** 2
    f = f / JY * 1e3
    return f if np.ndim(wavelength_um) else float(f[0])


def sphere_geometry(phase_angle_deg):
    """Sun and observer directions for a sphere at a given phase angle (any frame works for a sphere)."""
    a = np.radians(phase_angle_deg)
    return np.array([1.0, 0.0, 0.0]), np.array([np.cos(a), np.sin(a), 0.0])


def spherical_neatm_flux(diameter_km, phase_angle_deg, r_au, delta_au, wavelength_um, pV, eta, eps=0.9,
                         solar_constant=SOLAR_CONSTANT, q=None, relative_emissivity=1.0, n=256):
    """Independent spherical NEATM (Gauss-Legendre quadrature over the day side), mJy.

    Used as the reference for the mesh model; follows Harris (1998), Eq. 1 and 2.
    """
    R = diameter_km * 1e3 / 2.0
    al = np.radians(phase_angle_deg)
    # coordinates: Sun along +x; theta = angle from the sub-solar point, phi = azimuth around x
    xt, wt = np.polynomial.legendre.leggauss(n)
    theta = 0.25 * np.pi * (xt + 1.0)                          # 0..pi/2 (day side only)
    wth = 0.25 * np.pi * wt
    xp, wp = np.polynomial.legendre.leggauss(2 * n)
    phi = np.pi * (xp + 1.0)                                   # 0..2pi
    wph = np.pi * wp
    TH, PH = np.meshgrid(theta, phi, indexing="ij")
    nx, ny = np.cos(TH), np.sin(TH) * np.cos(PH)
    mu = nx * np.cos(al) + ny * np.sin(al)
    T = subsolar_temperature(r_au, pV, eta, eps, solar_constant, q) * np.cos(TH) ** 0.25
    dA = R ** 2 * np.sin(TH) * np.outer(wth, wph)
    w = np.where(mu > 0, mu, 0.0) * dA
    lam = np.atleast_1d(np.asarray(wavelength_um, float))
    f = np.array([np.sum(planck_nu(l, T) * w) for l in lam])
    f = eps * np.atleast_1d(relative_emissivity) * f / (delta_au * AU_M) ** 2 / JY * 1e3
    return f if np.ndim(wavelength_um) else float(f[0])
