"""Convex triangular shape models: sphere, triaxial ellipsoid, or any closed convex mesh (e.g. from DAMIT).

All lengths are in km. Facet normals point outwards. Visibility is handled with the convex-body rule
(a facet is lit if n.s > 0 and seen if n.o > 0); concave shapes would also need shadowing, which is not
implemented.
"""
from dataclasses import dataclass

import numpy as np

__all__ = ["Mesh", "icosphere", "sphere", "ellipsoid", "load_obj", "ellipsoid_projected_area"]


@dataclass(frozen=True)
class Mesh:
    """Closed triangular mesh.

    Attributes
    ----------
    vertices : (N, 3) array, km
    faces : (M, 3) int array, counter-clockwise seen from outside
    """
    vertices: np.ndarray
    faces: np.ndarray

    def __post_init__(self):
        v = np.asarray(self.vertices, float)
        f = np.asarray(self.faces, int)
        if v.ndim != 2 or v.shape[1] != 3 or f.ndim != 2 or f.shape[1] != 3:
            raise ValueError("vertices must be (N, 3) and faces (M, 3)")
        object.__setattr__(self, "vertices", v)
        object.__setattr__(self, "faces", f)
        cross = self._cross()
        if np.sum(np.einsum("ij,ij->i", cross, self.centers)) < 0:   # inward winding: flip
            object.__setattr__(self, "faces", f[:, ::-1].copy())

    def _cross(self):
        p0, p1, p2 = (self.vertices[self.faces[:, k]] for k in range(3))
        return np.cross(p1 - p0, p2 - p0)

    @property
    def centers(self):
        return self.vertices[self.faces].mean(axis=1)

    @property
    def areas(self):
        return 0.5 * np.linalg.norm(self._cross(), axis=1)

    @property
    def normals(self):
        c = self._cross()
        return c / np.linalg.norm(c, axis=1)[:, None]

    @property
    def surface_area(self):
        return float(self.areas.sum())

    @property
    def volume(self):
        p0, p1, p2 = (self.vertices[self.faces[:, k]] for k in range(3))
        return float(abs(np.einsum("ij,ij->i", p0, np.cross(p1, p2)).sum()) / 6.0)

    @property
    def volume_equivalent_diameter(self):
        return 2.0 * (3.0 * self.volume / (4.0 * np.pi)) ** (1.0 / 3.0)

    def scaled(self, factor):
        """Return a copy scaled by `factor` (scalar or 3 per-axis factors)."""
        return Mesh(self.vertices * np.asarray(factor, float), self.faces)

    def projected_area(self, direction):
        """Area of the silhouette seen from `direction` (unit vector, body frame), km^2 (convex shapes)."""
        d = np.asarray(direction, float)
        d = d / np.linalg.norm(d)
        mu = self.normals @ d
        return float(np.sum(self.areas * np.clip(mu, 0.0, None)))

    def area_equivalent_diameter(self, direction):
        """Diameter of the disk with the area of the silhouette seen from `direction`, km."""
        return 2.0 * np.sqrt(self.projected_area(direction) / np.pi)


def icosphere(subdivisions=5):
    """Unit sphere from a subdivided icosahedron (20 * 4**subdivisions faces)."""
    t = (1.0 + 5 ** 0.5) / 2.0
    v = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
         (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    f = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6),
         (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10),
         (8, 6, 7), (9, 8, 1)]
    verts = [np.array(p, float) / np.linalg.norm(p) for p in v]
    faces = f
    for _ in range(subdivisions):
        cache = {}

        def mid(i, j):
            key = (min(i, j), max(i, j))
            if key not in cache:
                m = verts[i] + verts[j]
                verts.append(m / np.linalg.norm(m))
                cache[key] = len(verts) - 1
            return cache[key]

        new = []
        for a, b, c in faces:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            new += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        faces = new
    return Mesh(np.array(verts), np.array(faces))


def sphere(diameter, subdivisions=5):
    """Sphere of the given diameter (km)."""
    return icosphere(subdivisions).scaled(diameter / 2.0)


def ellipsoid(a, b, c, subdivisions=5):
    """Triaxial ellipsoid with semi-axes a, b, c (km) along body x, y, z (z = spin axis by convention)."""
    return icosphere(subdivisions).scaled((a, b, c))


def load_obj(path, scale=1.0):
    """Read a Wavefront OBJ mesh (v / f lines only; DAMIT shape files use this format)."""
    v, f = [], []
    with open(path) as fh:
        for line in fh:
            p = line.split()
            if not p:
                continue
            if p[0] == "v":
                v.append([float(x) for x in p[1:4]])
            elif p[0] == "f":
                f.append([int(x.split("/")[0]) - 1 for x in p[1:4]])
    return Mesh(np.array(v) * scale, np.array(f))


def ellipsoid_projected_area(a, b, c, direction):
    """Analytic silhouette area of an ellipsoid seen from `direction` (body frame): pi*a*b*c*sqrt(sum u_i^2/ax_i^2)."""
    u = np.asarray(direction, float)
    u = u / np.linalg.norm(u)
    return float(np.pi * a * b * c * np.sqrt((u[0] / a) ** 2 + (u[1] / b) ** 2 + (u[2] / c) ** 2))
