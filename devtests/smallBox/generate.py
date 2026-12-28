#!/usr/bin/env python3
"""Generate the inputs of the smallBox test (cases/<name>/simulation.json).

Random charged particles in periodic boxes with few cells of the neighbour list per dimension
(cells = floor(L / (cutOffVerletFactor x cutOff))), one step with the "None" integrator, PotentialMeasure of
every particle (Debye-Hueckel). check.py compares with the sum over all pairs.
Before the fix, with 2 cells some pairs were counted twice, and with 0 cells the grid was not valid.

Only the Python standard library is used. Run from this folder: python3 generate.py
"""
import json
import os
import random

HERE = os.path.dirname(os.path.abspath(__file__))
CUTOFF = 3.0

# name: (box, cutOffVerletFactor, number of particles)
CASES = {
    "cells_3":        ([10.5, 10.5, 10.5], 1.1, 200),   # control: right also before the fix
    "cells_2":        ([8.0, 8.0, 8.0], 1.1, 120),
    "cells_2_3_5":    ([8.0, 10.5, 17.0], 1.1, 250),
    "cells_4_1_2":    ([14.0, 6.3, 8.0], 1.1, 150),
    "cells_1":        ([6.2, 6.2, 6.2], 1.1, 70),
    "cells_0":        ([6.5, 6.5, 6.5], 2.5, 80),       # box smaller than the Verlet cutoff, but not than 2 x cutoff
    "box_below_2rc":  ([5.0, 5.0, 5.0], 1.1, 40),       # only the closest image interacts: a warning must be given
}


def min_image(d, box):
    return [x - b * round(x / b) for x, b in zip(d, box)]


def positions(box, n, rng):
    """Random positions, at least 0.8 apart. Pairs too close to the cutoff or to half a box (where single
    precision could fall on either side) are avoided."""
    pos = []
    while len(pos) < n:
        p = [round(rng.uniform(-b / 2, b / 2), 5) for b in box]
        for q in pos:
            d = min_image([a - b for a, b in zip(p, q)], box)
            r = sum(x * x for x in d) ** 0.5
            if r < 0.8 or abs(r - CUTOFF) < 5e-4 or (r < CUTOFF and any(b / 2 - abs(x) < 5e-4 for x, b in zip(d, box))):
                break
        else:
            pos.append(p)
    return pos


def simulation(name, box, factor, n):
    pos = positions(box, n, random.Random(name))
    return {
        "system": {"info": {"type": ["Simulation", "Information"], "parameters": {"name": name}}},
        "global": {
            "units": {"type": ["Units", "None"]},
            "types": {"type": ["Types", "Basic"], "labels": ["name", "mass", "radius", "charge"],
                      "data": [["A", 1.0, 0.5, 1.0], ["B", 1.0, 0.5, -0.6]]},
            "ensemble": {"type": ["Ensemble", "NVT"], "labels": ["box", "temperature"], "data": [[box, 1.0]]},
        },
        "integrator": {
            "none": {"type": ["None", "None"]},
            "schedule": {"type": ["Schedule", "Integrator"], "labels": ["order", "integrator", "steps"],
                         "data": [[1, "none", 1]]},
        },
        "state": {"labels": ["id", "position"], "data": [[i, p] for i, p in enumerate(pos)]},
        "topology": {
            "structure": {"labels": ["id", "type"], "data": [[i, "AB"[i % 2]] for i in range(n)]},
            "forceField": {
                "nl": {"type": ["VerletConditionalListSet", "all"], "parameters": {"cutOffVerletFactor": factor}},
                "pot": {"type": ["NonBonded", "DebyeHuckel"],
                        "parameters": {"condition": "all", "debyeLength": 2.0, "dielectricConstant": 1.0, "cutOff": CUTOFF}},
            },
        },
        "simulationStep": {
            "potential": {"type": ["ParticlesListMeasure", "PotentialMeasure"],
                          "parameters": {"intervalStep": 1, "outputFilePath": "pot.dat"},
                          "labels": ["id"], "data": [[i] for i in range(n)]},
        },
    }


def write(path, sim):
    """json.dumps, with the rows of the tables in a single line"""
    text = json.dumps(sim, indent=1)
    import re
    one_line = lambda m: " ".join(m.group(0).split()) if len(" ".join(m.group(0).split())) < 100 else m.group(0)
    text = re.sub(r"\[[^\[\]{}]*\]", one_line, text)
    text = re.sub(r"\[(?:[^\[\]{}]|\[[^\[\]{}]*\])*\]", one_line, text)
    with open(path, "w") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    for name, (box, factor, n) in CASES.items():
        d = os.path.join(HERE, "cases", name)
        os.makedirs(d, exist_ok=True)
        write(os.path.join(d, "simulation.json"), simulation(name, box, factor, n))
        print("written", os.path.relpath(d, HERE))
