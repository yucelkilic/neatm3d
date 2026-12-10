# neatm3d

[![tests](https://github.com/yucelkilic/neatm3d/actions/workflows/tests.yml/badge.svg)](https://github.com/yucelkilic/neatm3d/actions/workflows/tests.yml)

The Near-Earth Asteroid Thermal Model (NEATM; Harris 1998) on **spheres, triaxial ellipsoids and convex shape
models**, with least-squares fitting of size, beaming factor and albedo to thermal flux densities.

NEATM is usually applied to a sphere. For an elongated body whose shape and spin are known (from stellar
occultations or light-curve inversion), the projected area and the temperature distribution seen at each epoch
depend on the viewing geometry. `neatm3d` computes the NEATM flux of any closed convex triangular mesh at the
actual Sun and observer directions in the body frame.

## Install

```bash
pip install .            # from a clone
pip install .[test]      # with pytest
```

## Quick start

```python
import neatm3d as nm

# sphere at phase angle 3 deg
s, o = nm.sphere_geometry(3.0)
f = nm.thermal_flux(nm.sphere(200.0), s, o, r_au=17.2, delta_au=17.5,
                    wavelength_um=[70, 100, 160], pV=0.05, eta=1.2)      # mJy

# triaxial ellipsoid (semi-axes in km), directions in the body frame (z = spin axis)
m = nm.ellipsoid(134.0, 56.0, 43.0)
f = nm.thermal_flux(m, sun_dir=[0.6, 0.1, 0.8], obs_dir=[0.62, 0.12, 0.78],
                    r_au=17.2, delta_au=17.5, wavelength_um=70, pV=0.065, eta=1.2)

# fit eta with the size and albedo fixed
obs = [nm.Observation(70, 37.5, 1.4, 17.2, 17.5, [0.6, 0.1, 0.8], [0.62, 0.12, 0.78])]
res = nm.fit(obs, m, free=("eta",), init={"pV": 0.065})
print(res.params, res.errors, res.chi2)
```

Shapes: `nm.sphere(D)`, `nm.ellipsoid(a, b, c)`, `nm.load_obj(path)` (e.g. DAMIT models), or `nm.Mesh(vertices, faces)`.

## Model

Facet temperature `T = T_ss mu0^(1/4)` on the day side and zero on the night side, with
`T_ss = [S (1 - q pV) / (eta eps_b sigma r^2)]^(1/4)`; the phase integral defaults to `q = 0.336 pV + 0.479`
(Brucker et al. 2009) and `eps_b = 0.9`. The flux density is the sum of `eps_lambda B_nu(T) A mu / Delta^2` over
facets that are both lit and visible. Visibility uses the convex-body rule, so concave shapes are not handled
(no shadowing).

## Validation

`pytest` runs:
- mesh sphere vs an independent spherical NEATM quadrature (0.2 %), at several phase angles;
- invariance of a sphere under rotation; flux scaling with size and distance; Rayleigh-Jeans limit;
- energy balance: with `eta = 1` the emitted power equals the absorbed sunlight for a triaxial ellipsoid;
- mesh silhouette area and volume vs the analytic ellipsoid formulas;
- reproduction of the published NEATM fits of the Centaur (54598) Bienor from the same flux densities: spherical
  (Duffard et al. 2014; Lellouch et al. 2017) and elliptical, with the shape of Fernández-Valenzuela et al. 2017
  (Lellouch et al. 2017).

## References

- Brucker, M. J., Grundy, W. M., Stansberry, J. A., et al. 2009, Icarus, 201, 284.
  [doi:10.1016/j.icarus.2008.12.040](https://doi.org/10.1016/j.icarus.2008.12.040) (phase integral)
- Duffard, R., Pinilla-Alonso, N., Santos-Sanz, P., et al. 2014, A&A, 564, A92.
  [doi:10.1051/0004-6361/201322377](https://doi.org/10.1051/0004-6361/201322377) (validation: fluxes, spherical fit)
- Fernández-Valenzuela, E., Ortiz, J. L., Duffard, R., Morales, N., & Santos-Sanz, P. 2017, MNRAS, 466, 4147.
  [doi:10.1093/mnras/stw3264](https://doi.org/10.1093/mnras/stw3264) (validation: shape used in the elliptical fit)
- Harris, A. W. 1998, Icarus, 131, 291.
  [doi:10.1006/icar.1997.5865](https://doi.org/10.1006/icar.1997.5865) (NEATM)
- Lellouch, E., Moreno, R., Müller, T., et al. 2017, A&A, 608, A45.
  [doi:10.1051/0004-6361/201731676](https://doi.org/10.1051/0004-6361/201731676) (validation: spherical and elliptical fits)

## Citing

If you use `neatm3d` in published work, please cite it (GitHub: "Cite this repository", or
`CITATION.cff`). A DOI and the reference paper will be added here.

## License

BSD 3-Clause.
