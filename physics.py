"""Restricted three-body model of two passing disc galaxies (Toomre & Toomre 1972, ApJ 178, 623).

Each galaxy is one softened point mass. Its stars are massless: they feel both cores, but not
each other, and the cores do not feel them. The cost is therefore O(N) per step.

Units: G = 1 and the mass of the first core = 1. Lengths and times follow from those; no physical
scale is implied. This is synthetic data, not a model of an observed pair.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SOFTENING2 = 0.03  # softening length squared
DT = 0.008
N_STEPS = 830
R_MIN, R_MAX, R_SCALE = 0.05, 1.25, 0.42
FAR_RADIUS = 1.5  # a star farther than this from both cores counts as flung away
SPIRAL_STRENGTH = 0.75  # amplitude of the two-arm density pattern, 0 to 1
SPIRAL_PITCH = np.radians(20)
VERTICAL_SCATTER = 0.02


@dataclass(frozen=True)
class Encounter:
    """Starting conditions. A positive spin and a positive orbital angular momentum both point to +z."""

    n_stars: int = 90_000  # per galaxy
    mass2: float = 1.0
    separation: float = 3.24  # along x
    miss_distance: float = 1.24  # along y
    approach_speed: float = 0.72  # along x, towards each other
    drift_speed: float = 0.12  # along y
    tilt1: float = 28.0  # degrees, about the x axis
    tilt2: float = -38.0
    spin1: int = 1  # +1 turns with the orbit (prograde), -1 against it
    spin2: int = 1
    seed: int = 1972


def acceleration(offset: np.ndarray, mass: float) -> np.ndarray:
    """Softened gravity of a core at the origin on points at ``offset`` (..., 3)."""
    d2 = np.einsum("...i,...i->...", offset, offset) + SOFTENING2
    return offset * (-mass / (d2 * np.sqrt(d2)))[..., None]


def make_disc(n: int, mass: float, tilt: float, spin: int, rng: np.random.Generator):
    """Positions and velocities (n, 3) of a disc around a core at rest at the origin.

    The radii themselves are exponential, so the surface density goes as exp(-r / scale) / r. They
    are drawn from the truncated distribution; clipping the values would pile stars up on two rings.
    """
    low, high = np.exp(-R_MIN / R_SCALE), np.exp(-R_MAX / R_SCALE)
    r = -R_SCALE * np.log(low - rng.random(n) * (low - high))

    # Azimuth relative to the arm, with density 1 + A cos(2 phi): invert its cumulative
    # distribution on a table. The log-spiral trails the rotation.
    grid = np.linspace(0, 2 * np.pi, 2049)
    cumulative = (grid + SPIRAL_STRENGTH / 2 * np.sin(2 * grid)) / (2 * np.pi)
    phi = np.interp(rng.random(n), cumulative, grid) - np.log(r / R_MIN) / np.tan(SPIRAL_PITCH)
    phi *= spin

    z = rng.normal(0, VERTICAL_SCATTER, n)
    speed = spin * r * np.sqrt(mass) / (r**2 + z**2 + SOFTENING2) ** 0.75
    cos, sin = np.cos(phi), np.sin(phi)
    position = np.column_stack([r * cos, r * sin, z])
    velocity = np.column_stack([-speed * sin, speed * cos, np.zeros(n)])

    c, s = np.cos(np.radians(tilt)), np.sin(np.radians(tilt))
    rotate = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    return position @ rotate.T, velocity @ rotate.T


class Simulation:
    """Leapfrog (kick-drift-kick) integration of both cores and all stars.

    ``x``, ``v`` hold the stars, galaxy 1 first; ``core_x``, ``core_v`` the two cores.
    """

    def __init__(self, setup: Encounter = Encounter()):
        self.setup = setup
        self.mass = np.array([1.0, setup.mass2])
        relative_x = np.array([setup.separation, setup.miss_distance, 0.0])
        relative_v = np.array([-setup.approach_speed, setup.drift_speed, 0.0])
        share = np.array([-self.mass[1], self.mass[0]])[:, None] / self.mass.sum()
        self.core_x, self.core_v = share * relative_x, share * relative_v

        # One random stream per galaxy: changing one disc leaves the stars of the other the same
        streams = np.random.default_rng(setup.seed).spawn(2)
        tilts, spins = (setup.tilt1, setup.tilt2), (setup.spin1, setup.spin2)
        discs = [make_disc(setup.n_stars, self.mass[g], tilts[g], spins[g], streams[g]) for g in (0, 1)]
        self.x = np.concatenate([discs[g][0] + self.core_x[g] for g in (0, 1)])
        self.v = np.concatenate([discs[g][1] + self.core_v[g] for g in (0, 1)])
        self.home = np.repeat([0, 1], setup.n_stars)
        self.steps = 0
        self._update_accelerations()

    @property
    def time(self) -> float:
        return self.steps * DT

    def _update_accelerations(self) -> None:
        self.core_a = np.stack(
            [acceleration(self.core_x[g] - self.core_x[1 - g], self.mass[1 - g]) for g in (0, 1)]
        )
        self.a = sum(acceleration(self.x - self.core_x[g], self.mass[g]) for g in (0, 1))

    def step(self, n: int = 1) -> None:
        for _ in range(n):
            self.core_v += self.core_a * (DT / 2)
            self.v += self.a * (DT / 2)
            self.core_x += self.core_v * DT
            self.x += self.v * DT
            self._update_accelerations()
            self.core_v += self.core_a * (DT / 2)
            self.v += self.a * (DT / 2)
            self.steps += 1

    def centre_of_mass(self) -> np.ndarray:
        return self.mass @ self.core_x / self.mass.sum()

    def core_distances(self) -> np.ndarray:
        """Distance of every star to core 1 and core 2, shape (2, stars)."""
        return np.stack([np.linalg.norm(self.x - c, axis=1) for c in self.core_x])

    def binding_energies(self) -> np.ndarray:
        """Specific energy of every star relative to each core alone, shape (2, stars)."""
        kinetic = np.stack([((self.v - v) ** 2).sum(axis=1) / 2 for v in self.core_v])
        return kinetic - self.mass[:, None] / np.sqrt(self.core_distances() ** 2 + SOFTENING2)

    def fates(self) -> tuple[np.ndarray, np.ndarray]:
        """Masks (captured, flung) over all stars; no star is in both.

        flung: farther than FAR_RADIUS from both cores. This is a place, not a verdict: many of
        these stars are still bound and would fall back later.
        captured: not flung, bound to the other core, and bound to it more tightly than to its own.
        """
        flung = (self.core_distances() > FAR_RADIUS).all(axis=0)
        energy = self.binding_energies()
        stars = np.arange(len(self.home))
        own, other = energy[self.home, stars], energy[1 - self.home, stars]
        return ~flung & (other < 0) & (other < own), flung

    def unbound(self) -> np.ndarray:
        """Mask of stars whose energy in the centre-of-mass frame exceeds the potential of both cores."""
        potential = (self.mass[:, None] / np.sqrt(self.core_distances() ** 2 + SOFTENING2)).sum(axis=0)
        return (self.v**2).sum(axis=1) / 2 > potential
