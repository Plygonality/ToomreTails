"""Render the encounter with the full star count to an MP4 file. Needs ffmpeg on the PATH.

python make_video.py encounter.mp4
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from physics import N_STEPS, Encounter, Simulation
from render import Camera, Renderer


def camera_at(progress: float) -> Camera:
    """Slow drift for progress 0 to 1, pulling back at the end as the tails grow."""
    t = np.clip((progress - 0.55) / 0.45, 0, 1)
    return Camera(-100 + 30 * progress, 62 - 14 * progress, 6.0 + 5.8 * t * t * (3 - 2 * t))


def frames(simulation: Simulation, renderer: Renderer, steps_per_frame: int, workers: int):
    """Yield (step, image) in order. The simulation runs ahead by at most one batch of frames."""
    stops = range(0, N_STEPS + 1, steps_per_frame)
    # NumPy and SciPy release the GIL in the heavy parts, so threads are enough
    with ThreadPoolExecutor(workers) as pool:
        for first in range(0, len(stops), 2 * workers):
            jobs = []
            for stop in stops[first : first + 2 * workers]:
                simulation.step(stop - simulation.steps)
                stars, cores = simulation.x.copy(), simulation.core_x.copy()
                jobs.append((stop, pool.submit(renderer.render, stars, cores, camera_at(stop / N_STEPS))))
            for stop, job in jobs:
                yield stop, job.result()


def write_video(path: str, simulation: Simulation, renderer: Renderer, fps: int, steps_per_frame: int):
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise SystemExit("ffmpeg was not found. Install it and make sure that it is on the PATH.")
    size = f"{renderer.width}x{renderer.height}"
    command = [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", size]
    command += ["-r", str(fps), "-i", "-", "-c:v", "libx264", "-crf", "17", "-preset", "medium"]
    command += ["-vf", "scale=out_color_matrix=bt709", "-colorspace", "bt709", "-color_primaries", "bt709"]
    command += ["-color_trc", "bt709", "-pix_fmt", "yuv420p", "-movflags", "+faststart", path]
    encoder = subprocess.Popen(command, stdin=subprocess.PIPE)
    try:
        for step, image in frames(simulation, renderer, steps_per_frame, os.cpu_count() or 1):
            encoder.stdin.write(image.tobytes())
            if step % 100 == 0:
                print(f"step {step}/{N_STEPS}", flush=True)
    finally:
        encoder.stdin.close()
        code = encoder.wait()
    if code:
        raise SystemExit(f"ffmpeg stopped with exit code {code}.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output", nargs="?", default="encounter.mp4")
    parser.add_argument("--stars", type=int, default=Encounter.n_stars, help="per galaxy")
    parser.add_argument("--size", type=int, nargs=2, default=(1920, 1080), metavar=("WIDTH", "HEIGHT"))
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--steps-per-frame", type=int, default=1)
    args = parser.parse_args()

    simulation = Simulation(Encounter(n_stars=args.stars))
    write_video(args.output, simulation, Renderer(*args.size), args.fps, args.steps_per_frame)
    captured, flung = simulation.fates()
    print(f"{args.output}: captured {captured.mean():.1%}, flung away from both {flung.mean():.1%}")


if __name__ == "__main__":
    main()
