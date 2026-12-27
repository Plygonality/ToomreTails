"""Interactive window with a reduced star count.

python window.py

A slider restarts the encounter with the new value. Drag the image to turn the camera, scroll to zoom.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D

from physics import N_STEPS, Encounter, Simulation
from render import Camera, Renderer
from style import GREY, GROUND, LINE, WHITE, FrameButton, make_slider, mono, sans

STEPS_PER_FRAME = 5
MAX_WIDTH = 1100  # pixels; a larger view, as on a high-DPI screen, is rendered smaller and enlarged
WIDTH, HEIGHT = 1100, 860  # of the window; the layout below is in these pixels, from the top left
SLIDERS = (  # field of Encounter, label, minimum, maximum
    ("mass2", "Mass of galaxy 2", 0.1, 3.0),
    ("approach_speed", "Approach speed", 0.1, 2.0),
    ("miss_distance", "Miss distance", 0.0, 3.0),
    ("tilt1", "Tilt of galaxy 1 (deg)", -90.0, 90.0),
    ("tilt2", "Tilt of galaxy 2 (deg)", -90.0, 90.0),
)


class Window:
    def __init__(self, n_stars: int = 6000):
        self.setup = Encounter(n_stars=n_stars)
        self.camera = Camera(-85, 55, 12)
        self.pool = ThreadPoolExecutor(2)
        self.paused = False
        self.drag = self.renderer = None

        size = (WIDTH / 100, HEIGHT / 100)
        self.figure = plt.figure("Galaxy encounter", figsize=size, dpi=100, facecolor=GROUND)
        self.view = self._axes(0, 48, WIDTH, 532)
        self.header = self._axes(700, 8, 352, 32)
        self.readouts = self._axes(600, 600, 452, 106)
        for axes in (self.view, self.header, self.readouts):
            axes.set_axis_off()
        self._add_frame()
        self._add_readouts()
        self._add_controls()

        connect = self.figure.canvas.mpl_connect
        connect("draw_event", lambda _event: self.paint())
        connect("button_press_event", self._on_press)
        connect("button_release_event", self._on_release)
        connect("motion_notify_event", self._on_move)
        connect("scroll_event", self._on_scroll)
        self.restart()
        self.timer = self.figure.canvas.new_timer(interval=15)
        self.timer.add_callback(self.advance)

    def _axes(self, left: float, top: float, width: float, height: float):
        rectangle = (left / WIDTH, 1 - (top + height) / HEIGHT, width / WIDTH, height / HEIGHT)
        return self.figure.add_axes(rectangle, facecolor=GROUND)

    def _add_frame(self) -> None:
        """Title, hairlines around the view, and the site's registration marks."""
        self.figure.text(48 / WIDTH, 1 - 24 / HEIGHT, "GALAXY ENCOUNTER", color=WHITE, va="center",
                         fontproperties=mono(9))  # fmt: skip
        for y in (47, 580):
            self.figure.add_artist(Line2D((0, 1), (1 - y / HEIGHT,) * 2, color=LINE, linewidth=1))
        marks = np.linspace(48, WIDTH - 48, 12) / WIDTH
        self.figure.add_artist(
            Line2D(marks, np.full(12, 1 - 836 / HEIGHT), linestyle="", marker="+", color="#454545",
                   markersize=8, markeredgewidth=0.8)
        )  # fmt: skip

    def _add_readouts(self) -> None:
        """Texts that change every frame. They are animated: a normal redraw leaves them out."""

        def text(axes, x, y, content, color, font, **options):
            return axes.text(x, y, content, color=color, fontproperties=font, animated=True,
                             transform=axes.transAxes, **options)  # fmt: skip

        self.step_label = text(self.header, 1, 0.5, "", GREY, mono(9), ha="right", va="center")
        self.numbers = []
        for x, title in ((0, "CAPTURED BY THE OTHER"), (0.53, "FLUNG AWAY FROM BOTH")):
            rule = Line2D((x, x + 0.47), (0.98, 0.98), color=LINE, linewidth=1, animated=True)
            self.readouts.add_line(rule)
            text(self.readouts, x, 0.88, title, GREY, mono(), va="top")
            total = text(self.readouts, x, 0.66, "", WHITE, sans(22), va="top")
            split = text(self.readouts, x, 0.16, "", GREY, mono(7.6), va="top")
            self.numbers.append((total, split))
        self.readouts.set(xlim=(0, 1), ylim=(0, 1))

    def _add_controls(self) -> None:
        self.sliders = {}
        for row, (field, label, low, high) in enumerate(SLIDERS):
            axes = self._axes(48, 616 + 43 * row, 480, 22)
            slider = make_slider(axes, label, low, high, getattr(self.setup, field))
            slider.on_changed(lambda value, field=field: self.change(**{field: value}))
            self.sliders[field] = slider

        self.flips = [
            FrameButton(self._axes(600 + 230 * g, 722, 222, 38), f"Flip spin of galaxy {g + 1}", action)
            for g, action in enumerate((lambda: self.flip("spin1"), lambda: self.flip("spin2")))
        ]
        actions = (("Pause", self.toggle_pause), ("Restart", self.restart), ("Defaults", self.reset))
        self.buttons = [
            FrameButton(self._axes(600 + 153.3 * column, 770, 145.3, 38), label, action)
            for column, (label, action) in enumerate(actions)
        ]

    # --- encounter

    def change(self, **fields) -> None:
        self.setup = replace(self.setup, **fields)
        for button, spin in zip(self.flips, (self.setup.spin1, self.setup.spin2)):
            if button.pressed != (spin < 0):
                button.set_pressed(spin < 0)
        self.restart()

    def restart(self) -> None:
        self.simulation = Simulation(self.setup)
        self.show()

    def reset(self) -> None:
        for slider in self.sliders.values():
            slider.reset()
        self.change(spin1=1, spin2=1)

    def toggle_pause(self) -> None:
        self.paused = not self.paused
        self.buttons[0].label.set_text("PLAY" if self.paused else "PAUSE")
        self.figure.canvas.draw_idle()

    def flip(self, field: str) -> None:
        self.change(**{field: -getattr(self.setup, field)})

    def advance(self) -> None:
        """One frame. The encounter stops at the last step and stays on screen."""
        left = N_STEPS - self.simulation.steps
        if not self.paused and left > 0:
            self.simulation.step(min(STEPS_PER_FRAME, left))
            self.show()

    # --- drawing

    def update_readouts(self) -> None:
        self.step_label.set_text(f"STEP {self.simulation.steps} / {N_STEPS}")
        for (total, split), mask in zip(self.numbers, self.simulation.fates()):
            one, two = (half.mean() for half in np.split(mask, 2))
            total.set_text(f"{mask.mean():.1%}")
            split.set_text(f"GALAXY 1 {one:.1%} / 2 {two:.1%}")

    def show(self) -> None:
        self.paint()
        for axes in (self.view, self.header, self.readouts):
            self.figure.canvas.blit(axes.bbox)

    def paint(self) -> None:
        """Draw one frame over the view and the readouts only, so that the sliders are not redrawn.

        The pixels go straight into the canvas buffer: Matplotlib's imshow needs 0.3 s per frame.
        """
        buffer = np.asarray(self.figure.canvas.get_renderer().buffer_rgba())
        box = self.view.bbox
        left, top = round(box.x0), buffer.shape[0] - round(box.y1)
        zoom = int(np.ceil(box.width / MAX_WIDTH))
        width, height = (int(length / zoom) // 2 * 2 for length in (box.width, box.height))
        if self.renderer is None or (self.renderer.width, self.renderer.height) != (width, height):
            self.renderer = Renderer(width, height, splat=0.002)

        image = self.renderer.render(self.simulation.x, self.simulation.core_x, self.camera, self.pool)
        image = image.repeat(zoom, axis=0).repeat(zoom, axis=1)
        buffer[top : top + image.shape[0], left : left + image.shape[1], :3] = image

        self.update_readouts()
        for axes in (self.header, self.readouts):
            box = axes.bbox
            rows = slice(buffer.shape[0] - round(box.y1), buffer.shape[0] - round(box.y0))
            buffer[rows, round(box.x0) : round(box.x1), :3] = np.multiply(to_rgb(GROUND), 255).round()
            for artist in (*axes.lines, *axes.texts):
                axes.draw_artist(artist)

    # --- camera

    def _on_press(self, event) -> None:
        if event.inaxes is self.view:
            self.drag = (event.x, event.y, self.camera)

    def _on_release(self, _event) -> None:
        self.drag = None

    def _on_move(self, event) -> None:
        if self.drag is not None:
            x, y, start = self.drag
            elevation = np.clip(start.elevation - (event.y - y) * 0.3, -89, 89)
            self.camera = replace(start, azimuth=start.azimuth - (event.x - x) * 0.3, elevation=elevation)
            self.show()

    def _on_scroll(self, event) -> None:
        if event.inaxes is self.view:
            distance = np.clip(self.camera.distance * 0.9**event.step, 3, 30)
            self.camera = replace(self.camera, distance=distance)
            self.show()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stars", type=int, default=6000, help="per galaxy")
    window = Window(parser.parse_args().stars)
    window.timer.start()
    plt.show()


if __name__ == "__main__":
    main()
