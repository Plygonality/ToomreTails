"""Flip the spin of one galaxy at a time and compare how many of its stars it loses.

python spin_experiment.py
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor

from physics import N_STEPS, Encounter, Simulation


def losses(setup: Encounter) -> list[tuple[float, float, float]]:
    """Per galaxy, the share of its stars that is flung away, captured, and unbound at the end."""
    simulation = Simulation(setup)
    simulation.step(N_STEPS)
    captured, flung = simulation.fates()
    unbound = simulation.unbound()
    return [tuple(mask[simulation.home == g].mean() for mask in (flung, captured, unbound)) for g in (0, 1)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stars", type=int, default=Encounter.n_stars, help="per galaxy")
    n = parser.parse_args().stars
    setups = [Encounter(n_stars=n), Encounter(n_stars=n, spin1=-1), Encounter(n_stars=n, spin2=-1)]
    with ThreadPoolExecutor(3) as pool:
        default, *flipped = pool.map(losses, setups)

    print("galaxy  spin           flung  captured  lost (both)  unbound")
    for g in (0, 1):
        rows = {"with orbit": default[g], "against": flipped[g][g]}
        for name, (flung, captured, unbound) in rows.items():
            lost = flung + captured
            print(f"{g + 1}       {name:12s} {flung:7.1%}   {captured:7.1%}      {lost:7.1%}  {unbound:7.1%}")
        (flung, captured, _), (flung2, captured2, _) = rows.values()
        print(
            f"        against / with: flung {flung2 / flung:.2f},"
            f" lost {(flung2 + captured2) / (flung + captured):.2f}"
        )


if __name__ == "__main__":
    main()
