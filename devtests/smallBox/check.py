#!/usr/bin/env python3
"""Check the smallBox test: energy and force of every particle against the sum over all pairs (closest image).

Per particle, UAMMD reports half the pair energy and the full pair force. The warning about a box smaller than
twice the cutoff must be in run.log only when it applies. Only the Python standard library is used.
Run from this folder after the runs: python3 check.py   (exit code 0 = all passed)
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ABS_TOL = 5e-6    # pot.dat has 6 decimals
REL_TOL = 5e-6    # relative to the sum of the absolute values of the pair terms (single precision)
WARNING = "is smaller than twice the cut-off"


def reference(sim):
    """{id: (energy, force, sum of |pair energies|, sum of |pair forces|)}, number of interacting pairs"""
    charge = {t[0]: t[3] for t in sim["global"]["types"]["data"]}
    q = [charge[t] for _, t in sim["topology"]["structure"]["data"]]
    pos = [p for _, p in sim["state"]["data"]]
    box = sim["global"]["ensemble"]["data"][0][0]
    par = sim["topology"]["forceField"]["pot"]["parameters"]
    lam, eps, rc = par["debyeLength"], par["dielectricConstant"], par["cutOff"]
    ref = [[0.0, [0.0] * 3, 0.0, 0.0] for _ in pos]
    n = 0
    for i in range(len(pos)):
        for j in range(i + 1, len(pos)):
            d = [a - b for a, b in zip(pos[j], pos[i])]
            d = [x - b * round(x / b) for x, b in zip(d, box)]
            r = math.sqrt(sum(x * x for x in d))
            if r > rc:
                continue
            n += 1
            e = q[i] * q[j] / eps * math.exp(-r / lam) / r
            f = -e / r * (1 / lam + 1 / r)            # force on i = f*d
            for k, s in ((i, 1.0), (j, -1.0)):
                ref[k][0] += e / 2
                ref[k][2] += abs(e) / 2
                ref[k][3] += abs(f) * r
                for c in range(3):
                    ref[k][1][c] += s * f * d[c]
    return ref, n


def read_pot(path):
    out = {}
    with open(path) as f:
        for line in f:
            if line.strip() and not line.lstrip().startswith("#"):
                v = line.split()
                out[int(float(v[0]))] = [float(x) for x in v[1:5]]
    return out


def main():
    all_ok = True
    print("  %-14s %-18s %6s %6s %9s %9s  %s" % ("case", "box", "cells", "pairs", "max|dE|", "max|dF|", "result"))
    for name in sorted(os.listdir(os.path.join(HERE, "cases"))):
        d = os.path.join(HERE, "cases", name)
        with open(os.path.join(d, "simulation.json")) as f:
            sim = json.load(f)
        box = sim["global"]["ensemble"]["data"][0][0]
        ff = sim["topology"]["forceField"]
        rc = ff["pot"]["parameters"]["cutOff"]
        cells = [int(b / (rc * ff["nl"]["parameters"]["cutOffVerletFactor"])) for b in box]
        ref, n = reference(sim)
        problems, de, df = [], float("nan"), float("nan")
        try:
            out = read_pot(os.path.join(d, "pot.dat"))
            de = max(abs(out[i][0] - r[0]) for i, r in enumerate(ref))
            df = max(abs(out[i][1 + c] - r[1][c]) for i, r in enumerate(ref) for c in range(3))
            # "not <=" so that nan is a failure
            bad = [i for i, r in enumerate(ref) if not abs(out[i][0] - r[0]) <= ABS_TOL + REL_TOL * r[2]
                   or not all(abs(out[i][1 + c] - r[1][c]) <= ABS_TOL + REL_TOL * r[3] for c in range(3))]
            if bad:
                problems.append("%d of %d particles wrong" % (len(bad), len(ref)))
        except (OSError, KeyError) as e:
            problems.append("no valid pot.dat (%s)" % e)
        try:
            with open(os.path.join(d, "run.log"), errors="replace") as f:
                warned = WARNING in f.read()
            if warned != (min(box) < 2 * rc):
                problems.append("warning about the box %s" % ("not expected" if warned else "missing"))
        except OSError:
            problems.append("no run.log")
        all_ok &= not problems
        print("  %-14s %-18s %6s %6d %9.1e %9.1e  %s" % (name, " ".join("%g" % b for b in box), "%d,%d,%d" % tuple(cells),
                                                        n, de, df, "FAIL: " + "; ".join(problems) if problems else "PASS"))
    print("  smallBox numerical check:", "ALL PASSED" if all_ok else "FAILED")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
