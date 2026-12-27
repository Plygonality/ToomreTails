"""Density-splat renderer: stars are added into float buffers, blurred, and tone-mapped with asinh.

Brightness is in units of surface density (fraction of a galaxy's stars per unit area), so an image
keeps its exposure when the number of stars or the resolution changes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter

# Plain floats, so that the buffers stay float32
BLUE, ROSE = (0.30, 0.56, 1.0), (1.0, 0.36, 0.56)
WHITE_HOT = (1.0, 0.97, 0.92)
KNEE = 0.006  # surface density where asinh turns from linear to logarithmic; sets the tail visibility
PEAK = 14.0  # surface density that maps to full brightness
CORE_GLOW = ((0.016, 60.0), (0.07, 0.8))  # (radius, peak surface density) of the light of a core
FIELD_OF_VIEW = np.radians(40)  # vertical
NEAR = 0.2


@dataclass(frozen=True)
class Camera:
    """Perspective camera that looks at the centre of mass. Angles in degrees; z is up."""

    azimuth: float = -90.0
    elevation: float = 60.0
    distance: float = 8.0

    def axes(self) -> np.ndarray:
        """Rows: right, up, and the direction from the origin to the camera."""
        a, e = np.radians(self.azimuth), np.radians(self.elevation)
        return np.array(
            [
                [-np.sin(a), np.cos(a), 0],
                [-np.sin(e) * np.cos(a), -np.sin(e) * np.sin(a), np.cos(e)],
                [np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)],
            ]
        )

    def project(self, points: np.ndarray, width: int, height: int, at_infinity: bool = False):
        """Pixel coordinates and the scale (pixels per unit length) of each point; scale 0 is unseen."""
        right, up, back = (points @ self.axes().T).T
        depth = (0 if at_infinity else self.distance) - back
        focal = height / 2 / np.tan(FIELD_OF_VIEW / 2)
        scale = np.where(depth > NEAR, focal / np.maximum(depth, NEAR), 0)
        return width / 2 + right * scale, height / 2 - up * scale, scale


def deposit(px: np.ndarray, py: np.ndarray, weight: np.ndarray, width: int, height: int) -> np.ndarray:
    """Add points to a float image, each shared over its four nearest pixels to avoid flicker."""
    ix, iy = np.floor(px - 0.5), np.floor(py - 0.5)
    keep = (weight > 0) & (ix >= 0) & (iy >= 0) & (ix < width - 1) & (iy < height - 1)
    fx, fy, weight = (px - 0.5 - ix)[keep], (py - 0.5 - iy)[keep], weight[keep]
    index = iy[keep].astype(np.int64) * width + ix[keep].astype(np.int64)
    image = np.zeros(width * height)
    for shift, share in (
        (0, (1 - fx) * (1 - fy)),
        (1, fx * (1 - fy)),
        (width, (1 - fx) * fy),
        (width + 1, fx * fy),
    ):
        image += np.bincount(index + shift, weight * share, width * height)
    return image.reshape(height, width).astype(np.float32)


class Renderer:
    def __init__(self, width: int, height: int, splat: float = 0.0014, n_background: int = 1400):
        """``splat`` is the radius of a star's splat as a fraction of the image height."""
        if width % 2 or height % 2:
            raise ValueError(f"The image size must be even, not {width}x{height}")
        self.width, self.height = width, height
        self.sigma = max(splat * height, 0.6)
        rng = np.random.default_rng(7)
        sky = rng.normal(size=(n_background * 12, 3))  # over the whole sphere; about 1/12 is in view
        self.sky = sky / np.linalg.norm(sky, axis=1)[:, None]
        self.sky_flux = np.minimum(0.14 * rng.random(len(sky)) ** -0.5, 0.8)
        self._last_sky = None  # (camera, image); a still camera needs no new background
        self.dither = rng.random((height, width, 1), dtype=np.float32)

    def background(self, camera: Camera) -> np.ndarray:
        last = self._last_sky
        if last is not None and last[0] == camera:
            return last[1]
        px, py, scale = camera.project(self.sky, self.width, self.height, at_infinity=True)
        sigma = max(0.0008 * self.height, 0.55)
        flux = np.where(scale > 0, self.sky_flux, 0) * 2 * np.pi * sigma**2
        image = gaussian_filter(deposit(px, py, flux, self.width, self.height), sigma)
        self._last_sky = (camera, image)
        return image

    def surface_density(self, stars: np.ndarray, camera: Camera) -> np.ndarray:
        """Splatted surface density of one galaxy, as the fraction of its stars per unit area."""
        px, py, scale = camera.project(stars, self.width, self.height)
        image = deposit(px, py, scale**2 / len(stars), self.width, self.height)
        # A narrow kernel keeps the grain; the wide one joins sparse tail stars into a faint glow.
        # The glow is made at half resolution, and the narrow blur after it hides the coarser pixels.
        half = image.reshape(self.height // 2, 2, self.width // 2, 2).mean(axis=(1, 3))
        glow = gaussian_filter(half, 2 * self.sigma, truncate=3).repeat(2, axis=0).repeat(2, axis=1)
        return gaussian_filter(0.7 * image + 0.3 * glow, self.sigma, truncate=3)

    def core_light(self, cores: np.ndarray, camera: Camera) -> np.ndarray:
        light = np.zeros((self.height, self.width), np.float32)
        x, y = np.arange(self.width) + 0.5, np.arange(self.height) + 0.5
        for cx, cy, scale in zip(*camera.project(cores, self.width, self.height)):
            if scale == 0:
                continue
            for radius, peak in CORE_GLOW:
                width2 = 2 * (radius * scale) ** 2
                light += peak * np.outer(np.exp(-((y - cy) ** 2) / width2), np.exp(-((x - cx) ** 2) / width2))
        return light

    def render(self, stars: np.ndarray, cores: np.ndarray, camera: Camera, pool=None) -> np.ndarray:
        """RGB image (height, width, 3), uint8. ``stars`` holds galaxy 1 first, both of equal size.

        With a thread ``pool`` the two galaxies are splatted at the same time.
        """
        run = pool.map if pool else map
        blue, rose = run(lambda half: self.surface_density(half, camera), np.split(stars, 2))
        core = self.core_light(cores, camera)
        total = blue + rose + core
        # asinh(x) = log(x + sqrt(x^2 + 1)): NumPy has fast code for log, but not for arcsinh
        scaled = total / KNEE
        tone = np.minimum(np.log(scaled + np.sqrt(scaled * scaled + 1)) / math.asinh(PEAK / KNEE), 1)

        # Hue from the mix of the sources, brightness from the tone curve: colour survives compression
        heat = np.clip((tone - 0.62) / 0.38, 0, 1)
        heat *= np.sqrt(heat)
        mix = tone * (1 - heat) / np.maximum(total, 1e-12)
        sky = self.background(camera) * (1 - tone)
        rgb = np.empty((self.height, self.width, 3), np.float32)
        for c in range(3):
            source = blue * BLUE[c] + rose * ROSE[c] + core * WHITE_HOT[c]
            rgb[..., c] = source * mix + WHITE_HOT[c] * heat * tone + sky
        return (np.minimum(rgb, 1) * 254 + self.dither).astype(np.uint8)  # dither hides banding
