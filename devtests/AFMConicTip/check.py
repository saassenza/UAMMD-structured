#!/usr/bin/env python3
"""Check AFMConicTip (inputs from upstream's Tests/AFMConicTip): energies and forces at step 0.
The expected values do not use the formulas of the program: the closest point of the tip is found by
numerical minimisation over its profile (sphere arc, then cone line). Python standard library only."""
import json, math, sys

TOL = 2e-3   # relative
with open("parameters.json") as f:
    par = json.load(f)
with open("cases/threeTips/simulation.json") as f:
    state = json.load(f)["state"]
c = state["labels"].index("position")
pos = {row[0]: row[c] for row in state["data"]}

measure = {}                       # only the first measure (step 0)
with open("cases/threeTips/forces.dat") as f:
    for line in f:
        if line.strip().startswith("#"):
            if line.split()[1].isdigit() and measure:
                break
            continue
        v = [float(x) for x in line.split()]
        measure[int(v[0])] = v[1:5]

R = par["radiusTip"]

def minimise(fun, a, b):           # golden section
    g = (math.sqrt(5) - 1) / 2
    for _ in range(90):
        x1, x2 = b - g * (b - a), a + g * (b - a)
        if fun(x1) < fun(x2): b = x2
        else: a = x1
    return (a + b) / 2

def closest(rho, z, angle):
    arc  = lambda t: (R * math.sin(t), -R * math.cos(t))
    cone = lambda h: (R * math.cos(angle) + h * math.sin(angle), -R * math.sin(angle) + h * math.cos(angle))
    d2 = lambda p: (p[0] - rho) ** 2 + (p[1] - z) ** 2
    t = minimise(lambda x: d2(arc(x)), 0.0, math.pi / 2 - angle)
    h = minimise(lambda x: d2(cone(x)), 0.0, 2 * par["coneHeight"])
    return min(arc(t), cone(h), key=d2)

all_ok, offset = True, 0
for i, n in enumerate(par["N"]):
    eps, sig, ang = par["epsilon"][i], par["sigma"][i], par["tipAngle"][i]
    A, B = (1.0, -2.0) if eps < 0 else (0.0, 1.0)
    eps = abs(eps)
    tip = pos[offset]
    dE = dF = maxE = maxF = 0.0
    total = [0.0] * 3
    for j in range(offset + 1, offset + n + 1):
        d = [pos[j][k] - tip[k] for k in range(3)]
        rho = math.hypot(d[0], d[1])
        p = closest(rho, d[2], ang)
        nr, nz = rho - p[0], d[2] - p[1]
        dist = math.hypot(nr, nz)
        s6 = (sig / dist) ** 6
        e = eps * (A * s6 * s6 + B * s6)
        fm = eps * 6 * (2 * A * s6 * s6 + B * s6) / dist / dist
        F = [fm * nr * d[0] / rho, fm * nr * d[1] / rho, fm * nz]
        total = [total[k] + F[k] for k in range(3)]
        dE = max(dE, abs(measure[j][0] - e)); maxE = max(maxE, abs(e))
        dF = max([dF] + [abs(measure[j][1 + k] - F[k]) for k in range(3)])
        maxF = max([maxF] + [abs(x) for x in F])
    K = [par["Kxy"][i], par["Kxy"][i], par["K"][i]]
    ftip = [K[k] * (par["chipPos"][i][k] - tip[k]) - total[k] for k in range(3)]
    dT = max(abs(measure[offset][1 + k] - ftip[k]) for k in range(3))
    ok = dE < TOL * maxE and dF < TOL * maxF and dT < TOL * max([maxF] + [abs(x) for x in ftip])
    all_ok = all_ok and ok
    print("tip %d, angle %.3f rad: max|dE| %.1e (of %.2f)  max|dF| %.1e (of %.2f)  tip |dF| %.1e  %s"
          % (i, ang, dE, maxE, dF, maxF, dT, "PASS" if ok else "FAIL"))
    offset += n + 1
print("AFMConicTip numerical check:", "ALL PASSED" if all_ok else "FAILED")
sys.exit(0 if all_ok else 1)
