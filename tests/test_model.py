import numpy as np
import pytest
from scipy.integrate import quad

import neatm3d as nm

WL = np.array([24.0, 70.0, 100.0, 160.0, 1290.0])
GEOM = dict(r_au=17.2, delta_au=17.5, pV=0.05, eta=1.2)


def test_planck_integral():
    """integral of B_nu over nu = sigma T^4 / pi."""
    T = 60.0
    c = 2.99792458e8
    val, _ = quad(lambda nu: nm.planck_nu(c / nu * 1e6, T), 1e9, 1e15, limit=500, points=[1e11, 1e12, 1e13])
    assert val == pytest.approx(5.670374419e-8 * T ** 4 / np.pi, rel=1e-6)


def test_mesh_sphere_matches_analytic_sphere():
    for alpha in (0.0, 3.0, 20.0):
        s, o = nm.sphere_geometry(alpha)
        mesh = nm.thermal_flux(nm.sphere(200.0, 6), s, o, wavelength_um=WL, **GEOM)
        ref = nm.spherical_neatm_flux(200.0, alpha, wavelength_um=WL, **GEOM)
        np.testing.assert_allclose(mesh, ref, rtol=2e-3)


def test_sphere_independent_of_orientation():
    rng = np.random.default_rng(1)
    m = nm.sphere(200.0, 5)
    s0, o0 = nm.sphere_geometry(10.0)
    ref = nm.thermal_flux(m, s0, o0, wavelength_um=WL, **GEOM)
    for _ in range(5):
        Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        np.testing.assert_allclose(nm.thermal_flux(m, Q @ s0, Q @ o0, wavelength_um=WL, **GEOM), ref, rtol=3e-3)


def test_scaling_laws():
    m = nm.ellipsoid(130, 60, 45, 4)
    s, o = np.array([1.0, 0.2, 0.3]), np.array([1.0, 0.25, 0.3])
    f1 = nm.thermal_flux(m, s, o, wavelength_um=WL, **GEOM)
    f2 = nm.thermal_flux(m.scaled(2.0), s, o, wavelength_um=WL, **GEOM)
    np.testing.assert_allclose(f2, 4 * f1, rtol=1e-12)
    g = dict(GEOM, delta_au=2 * GEOM["delta_au"])
    np.testing.assert_allclose(nm.thermal_flux(m, s, o, wavelength_um=WL, **g), f1 / 4, rtol=1e-12)


def test_rayleigh_jeans_limit_scales_with_eta():
    """At long wavelength B_nu ~ T, so the flux scales as eta^(-1/4)."""
    s, o = nm.sphere_geometry(0.0)
    m = nm.sphere(100.0, 4)
    f1 = nm.thermal_flux(m, s, o, wavelength_um=1e5, **dict(GEOM, eta=1.0))
    f2 = nm.thermal_flux(m, s, o, wavelength_um=1e5, **dict(GEOM, eta=2.0))
    assert f2 / f1 == pytest.approx(2 ** -0.25, rel=2e-3)


def test_emitted_power_equals_absorbed_power_eta1():
    """With eta = 1, sum of eps sigma T^4 over the surface equals the absorbed sunlight, for any convex shape."""
    m = nm.ellipsoid(134, 56, 43, 5)
    s = np.array([0.3, -0.5, 0.8]) / np.linalg.norm([0.3, -0.5, 0.8])
    r, pV, eps = 17.0, 0.0665, 0.9
    mu0 = m.normals @ s
    T = nm.subsolar_temperature(r, pV, 1.0, eps) * np.clip(mu0, 0, None) ** 0.25
    emitted = np.sum(eps * 5.670374419e-8 * T ** 4 * m.areas)
    absorbed = nm.SOLAR_CONSTANT * (1 - nm.q_brucker(pV) * pV) / r ** 2 * nm.ellipsoid_projected_area(134, 56, 43, s)
    assert emitted == pytest.approx(absorbed, rel=2e-3)


def test_ellipsoid_projected_area_and_volume():
    a, b, c = 134.1, 56.4, 43.5
    m = nm.ellipsoid(a, b, c, 6)
    rng = np.random.default_rng(2)
    for u in rng.normal(size=(10, 3)):
        assert m.projected_area(u) == pytest.approx(nm.ellipsoid_projected_area(a, b, c, u), rel=1e-3)
    assert m.volume_equivalent_diameter == pytest.approx(2 * (a * b * c) ** (1 / 3), rel=1e-3)


def test_triaxial_equal_axes_is_sphere():
    s, o = nm.sphere_geometry(5.0)
    np.testing.assert_allclose(nm.thermal_flux(nm.ellipsoid(80, 80, 80, 5), s, o, wavelength_um=WL, **GEOM),
                               nm.thermal_flux(nm.sphere(160, 5), s, o, wavelength_um=WL, **GEOM), rtol=1e-12)


def test_albedo_H_roundtrip():
    assert nm.albedo_from_H(7.57, nm.diameter_from_H(7.57, 0.043)) == pytest.approx(0.043)


def test_mesh_winding_is_outward():
    m = nm.ellipsoid(3, 2, 1, 2)
    flipped = nm.Mesh(m.vertices, m.faces[:, ::-1])
    assert np.all(np.einsum("ij,ij->i", flipped.normals, flipped.centers) > 0)
