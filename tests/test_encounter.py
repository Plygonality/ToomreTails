"""Tests of the physics, the image and the window, with 2,000 stars per galaxy."""

from __future__ import annotations

from functools import lru_cache

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

import physics  # noqa: E402
import render  # noqa: E402
import window  # noqa: E402

N = 2000


@lru_cache
def finished(**fields) -> physics.Simulation:
    simulation = physics.Simulation(physics.Encounter(n_stars=N, **fields))
    simulation.step(physics.N_STEPS)
    return simulation


@pytest.mark.parametrize("mass2", [1.0, 0.37])
def test_centre_of_mass_stays_at_the_origin(mass2):
    simulation = physics.Simulation(physics.Encounter(n_stars=1, mass2=mass2))
    for _ in range(physics.N_STEPS):
        simulation.step()
        assert np.abs(simulation.centre_of_mass()).max() < 1e-12


def test_core_orbit_conserves_energy_and_angular_momentum():
    def invariants(s):
        relative_x, relative_v = s.core_x[1] - s.core_x[0], s.core_v[1] - s.core_v[0]
        potential = -s.mass.sum() / np.sqrt(relative_x @ relative_x + physics.SOFTENING2)
        return relative_v @ relative_v / 2 + potential, np.cross(relative_x, relative_v)[2]

    start = invariants(physics.Simulation(physics.Encounter(n_stars=1)))
    end = invariants(finished())
    assert end[0] == pytest.approx(start[0], rel=1e-3)
    assert end[1] == pytest.approx(start[1], rel=1e-10)


def test_isolated_galaxy_stays_round():
    # A massless second core far away leaves galaxy 1 alone
    setup = physics.Encounter(n_stars=N, mass2=0.0, separation=1000.0)
    simulation = physics.Simulation(setup)

    def radii():
        return np.linalg.norm(simulation.x[:N] - simulation.core_x[0], axis=1)

    before = radii()
    simulation.step(300)
    after = radii()
    assert np.median(np.abs(after - before)) < 0.03
    assert abs(np.median(after) - np.median(before)) < 0.03
    # Round: the disc's two in-plane axes stay equally long, and it stays thin
    spread = np.linalg.svd(simulation.x[:N] - simulation.core_x[0], compute_uv=False)
    assert spread[1] / spread[0] > 0.93
    assert spread[2] / spread[0] < 0.1


def test_disc_follows_the_requested_distribution():
    x, v = physics.make_disc(50_000, 1.0, 0.0, 1, np.random.default_rng(0))
    r = np.hypot(x[:, 0], x[:, 1])
    assert r.min() >= physics.R_MIN and r.max() <= physics.R_MAX
    edges = np.linspace(physics.R_MIN, physics.R_MAX, 9)
    cumulative = -np.exp(-edges / physics.R_SCALE)
    expected = np.diff(cumulative) / (cumulative[-1] - cumulative[0])
    np.testing.assert_allclose(np.histogram(r, edges)[0] / len(r), expected, atol=0.01)
    assert (np.cross(x, v)[:, 2] > 0).all()


def test_encounter_throws_out_long_tails():
    _, flung = finished().fates()
    assert flung.mean() > 0.10


@pytest.mark.parametrize("galaxy", [0, 1])
def test_spin_against_the_orbit_loses_clearly_fewer_stars(galaxy):
    def lost(simulation):
        return [mask.reshape(2, N)[galaxy].mean() for mask in simulation.fates()]

    with_orbit = lost(finished())
    against = lost(finished(**{f"spin{galaxy + 1}": -1}))
    assert against[1] < 0.7 * with_orbit[1]  # flung away
    assert sum(against) < 0.5 * sum(with_orbit)  # flung away or captured


def test_no_star_is_lost_before_the_encounter():
    captured, flung = physics.Simulation(physics.Encounter(n_stars=N)).fates()
    assert not captured.any() and not flung.any()


def test_image_keeps_colours_tails_and_cores():
    simulation = finished()
    camera = render.Camera(-70, 48, 11.8)
    image = render.Renderer(480, 270).render(simulation.x, simulation.core_x, camera).astype(int)
    px, py, _ = camera.project(simulation.core_x, 480, 270)
    assert (image[py.astype(int), px.astype(int)].min(axis=1) > 200).all()  # cores are white
    assert (image.min(axis=2) > 200).mean() < 0.005  # and small
    lit = image.max(axis=2) > 40
    assert lit.mean() > 0.05  # the tails are visible
    blue, rose = image[..., 2] - image[..., 0], image[..., 0] - image[..., 2]
    assert (blue[lit] > 20).mean() > 0.1 and (rose[lit] > 20).mean() > 0.1


def test_window_controls_change_the_encounter(monkeypatch):
    app = window.Window(n_stars=200)
    app.advance()
    assert app.simulation.steps == window.STEPS_PER_FRAME
    app.sliders["mass2"].set_val(0.5)
    app.flip("spin2")
    assert app.simulation.steps == 0
    assert app.simulation.mass[1] == 0.5 and app.setup.spin2 == -1
    assert [button.pressed for button in app.flips] == [False, True]
    monkeypatch.setattr(window, "STEPS_PER_FRAME", 100)  # fewer frames to draw
    for _ in range(10):
        app.advance()
    assert app.simulation.steps == physics.N_STEPS
    captured, flung = app.simulation.fates()
    shown = [total.get_text() for total, _ in app.numbers]
    assert shown == [f"{captured.mean():.1%}", f"{flung.mean():.1%}"]
    app.reset()
    assert app.setup == physics.Encounter(n_stars=200)
