"""Look of the window, after the design system of https://plygonality.github.io.

Monochrome: near-black ground, white, one mid grey. Only the galaxies have a hue. Funnel Sans carries
text and numbers, JetBrains Mono the uppercase labels and the controls.
"""

from __future__ import annotations

from pathlib import Path

from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyBboxPatch
from matplotlib.widgets import Button, Slider

GROUND, WHITE, GREY = "#050505", "#ffffff", "#949494"
LINE, TRACK, HOVER = "#282828", "#414141", "#2c2c2c"  # the site's translucent whites over the ground

FONTS = Path(__file__).parent / "fonts"


def sans(size: float) -> FontProperties:
    return FontProperties(fname=FONTS / "FunnelSans-SemiBold.ttf", size=size)


def mono(size: float = 8.6) -> FontProperties:
    """Label font. The file has the site's letter spacing, which Matplotlib cannot set, built in."""
    return FontProperties(fname=FONTS / "JetBrainsMono-Label.ttf", size=size)


def make_slider(axes, label: str, low: float, high: float, value: float) -> Slider:
    """Thin track with a square thumb, the label above it on the left and the value on the right."""
    slider = Slider(
        axes, label, low, high, valinit=value, color=WHITE, track_color=TRACK, initcolor="none",
        handle_style={"facecolor": WHITE, "edgecolor": WHITE, "size": 11},
    )  # fmt: skip
    axes.lines[-1].set_marker("s")
    for bar in (slider.track, slider.poly):
        bar.set_y(0.42)
        bar.set_height(0.16)
    for text, x, align in ((slider.label, 0, "left"), (slider.valtext, 1, "right")):
        text.set(position=(x, 1.0), ha=align, va="bottom", color=WHITE, fontproperties=sans(10.5))
    return slider


class FrameButton(Button):
    """Outlined button with an uppercase label. ``pressed`` fills it white, as a chosen option."""

    def __init__(self, axes, label: str, action):
        super().__init__(axes, label.upper(), color=GROUND, hovercolor=GROUND)
        axes.set_axis_off()
        box = axes.get_window_extent()
        # A radius of 4 pixels, inside the axes so that the outline is not cut
        self.frame = FancyBboxPatch(
            (0.006, 0.03), 0.988, 0.94, transform=axes.transAxes, mutation_aspect=box.width / box.height,
            boxstyle=f"round,pad=0,rounding_size={4 / box.width}", linewidth=1, edgecolor="#505050",
        )  # fmt: skip
        axes.add_patch(self.frame)
        self.label.set_fontproperties(mono())
        self.pressed = self.hovered = False
        self.on_clicked(lambda _event: action())
        self.connect_event("motion_notify_event", self._on_hover)
        self.refresh()

    def refresh(self) -> None:
        self.frame.set_facecolor(WHITE if self.pressed else HOVER if self.hovered else GROUND)
        self.label.set_color(GROUND if self.pressed else WHITE)

    def set_pressed(self, pressed: bool) -> None:
        self.pressed = pressed
        self.refresh()
        self.ax.figure.canvas.draw_idle()

    def _on_hover(self, event) -> None:
        hovered = event.inaxes is self.ax
        if hovered != self.hovered:
            self.hovered = hovered
            self.refresh()
            self.ax.figure.canvas.draw_idle()
