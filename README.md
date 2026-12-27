# ToomreTails

Two disc galaxies pass each other, and tidal gravity pulls their stars into bridges and long tails.
The name comes from Alar and Jüri Toomre, who showed in 1972 that gravity alone can make such tails.
This is a simulation with synthetic data. It does not model an observed pair.

![The end of the default encounter, 180,000 stars](images/encounter.jpg)

## Main limitation

The stars do not attract each other, and there is no live dark matter halo. Nothing can therefore
take energy from the orbit: **there is no dynamical friction, and the cores never truly merge.** In a
real encounter this close, the galaxies would lose orbital energy, fall back and merge. The shapes of
young tails and bridges are the part to trust; the late evolution is not.

Also missing: gas, star formation, and the pull of the stars on the cores.

## Run it

Needs Python 3.11 or later. The video also needs [ffmpeg](https://ffmpeg.org) on the PATH. The window
needs Tk, which the Python installer for Windows includes, or a Qt binding such as PySide6.

```bash
git clone https://github.com/Plygonality/ToomreTails
cd ToomreTails
python -m pip install -r requirements.txt

python window.py                  # interactive, 6,000 stars per galaxy
python make_video.py out.mp4      # 1920x1080, 90,000 stars per galaxy
python spin_experiment.py         # the table below

python -m pip install pytest
python -m pytest                  # tests of the physics, the image and the window
```

![The interactive window, with the spin of galaxy 2 flipped](images/window.jpg)

In the window, a slider or spin button restarts the encounter with the new value. Drag the image to turn
the camera and scroll to zoom. The controls follow the design of
[plygonality.github.io](https://plygonality.github.io). `--stars` changes the star count of all three scripts.

## Method

The restricted method of Toomre & Toomre (1972, ApJ 178, 623): each galaxy is one massive core, and
the stars are massless particles that feel both cores. The cost is O(N) per step.

- Units: G = 1, mass of core 1 = 1. Gravity is softened: `a = -M r / (r^2 + 0.03)^1.5`.
- The cores attract each other with equal and opposite force, in the centre-of-mass frame.
- Leapfrog (kick-drift-kick), `dt = 0.008`, 830 steps.
- Stars start on circular orbits in the softened potential.

These points were open, and are choices of this project:

| Point | Choice |
|---|---|
| Mass of galaxy 2 | 1.0 |
| Starting orbit | Core 2 starts at (3.24, 1.24) from core 1, so 3.24 is the distance along x, not the total of 3.47. |
| Drift of 0.12 | It widens the offset. The cores then pass at 0.47. With the other sign they pass at 0.12, almost head-on, and the direction of spin hardly matters. |
| Disc tilts | About the x axis. |
| Spin | Both discs turn with the orbit (prograde). |
| Radii | The radii are exponential, so the surface density goes as exp(-r/0.42)/r. They are drawn from the range 0.05 to 1.25; clipping them would pile up stars on two rings. |
| Spiral | A density pattern in the starting positions only. Without self-gravity it winds up within a few turns. |

## What the percentages mean

- **Flung away**: farther than 1.5 from both cores. This is a place, not an escape. At the defaults it
  is 28.6% of the stars, but only 18.3% are unbound; the others would fall back later.
- **Captured**: not flung away, bound to the other core, and bound to it more tightly than to its own.

## Spin experiment

Measured at step 830 with 90,000 stars per galaxy. One galaxy at a time turns against the orbit; the
table gives the stars of that galaxy. "Lost" is flung away plus captured.

| Galaxy | Spin | Flung away | Captured | Lost |
|---|---|---|---|---|
| 1 | with the orbit | 29.0% | 19.8% | 48.8% |
| 1 | against it | 13.1% | 5.2% | 18.3% |
| 2 | with the orbit | 28.2% | 17.7% | 45.9% |
| 2 | against it | 16.0% | 1.2% | 17.2% |

A galaxy that spins against the orbit loses **0.37 times** as many stars, for both galaxies. For the
stars flung away alone, the ratio is 0.45 for galaxy 1 and 0.57 for galaxy 2. Stars that turn with
the orbit stay beside the passing core for longer, so its pull adds up.

## Files

| File | Content |
|---|---|
| `physics.py` | starting conditions, integrator, fate of the stars |
| `render.py` | additive splats in a float buffer, asinh tone curve, camera |
| `window.py` | interactive window |
| `style.py` | colours, fonts and controls of the window |
| `make_video.py` | video |
| `spin_experiment.py` | spin experiment |
| `fonts/` | Funnel Sans and JetBrains Mono, reduced to basic Latin, the second with wider letter spacing. Both are under the SIL Open Font License, included there. |

## Licence

The code is under the [MIT License](LICENSE). The fonts have their own licence, in `fonts/`.
