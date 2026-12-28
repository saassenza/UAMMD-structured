#!/usr/bin/env python3
"""Check restartBackup: (1) the restart continued traj.lammpstrj instead of overwriting it; (2) it started at
step 1000 and wrote the frames up to step 1900; (3) every frame, before and after the restart, follows the
exact solution r(n) = r0 + (r(0)-r0) (1 - 2 K dt)^n. Python standard library only."""
import sys
from generate import sim, R0, K, DT, NDIM
C = "cases/dimers/"
r_ini = [abs(sim["state"]["data"][2*d+1][1][2] - sim["state"]["data"][2*d][1][2]) for d in range(NDIM)]

def frames(path):
    lines = open(path).read().split("\n")
    out, i = [], 0
    while i < len(lines) and lines[i].startswith("ITEM: TIMESTEP"):
        n = int(lines[i + 3])
        z = [float(l.split()[4]) for l in lines[i + 9:i + 9 + n]]
        out.append((round(float(lines[i + 1])), z))
        i += 9 + n
    return out

first, both = open(C + "first/traj.lammpstrj").read(), open(C + "traj.lammpstrj").read()
ok1 = both.startswith(first) and len(both) > len(first)
print("trajectory continued after the restart:", "PASS" if ok1 else "FAIL (the first run's frames were lost)")

n1 = len(frames(C + "first/traj.lammpstrj"))
allf = frames(C + "traj.lammpstrj")
after = [t for t, _ in (allf[n1:] if ok1 else allf)]
ok2 = n1 == 20 and after in (list(range(1000, 2000, 100)), list(range(1100, 2000, 100)))
print("steps written after the restart: %s  %s" % (after, "PASS" if ok2 else "FAIL (expected 1000 ... 1900)"))

dev = max(abs(abs(z[2*d+1] - z[2*d]) - (R0 + (r_ini[d] - R0) * (1 - 2*K*DT) ** t)) for t, z in allf for d in range(NDIM))
ok3 = dev < 2e-3
print("max deviation from the exact solution: %.1e  %s" % (dev, "PASS" if ok3 else "FAIL"))
ok = ok1 and ok2 and ok3
print("restartBackup check:", "ALL PASSED" if ok else "FAILED")
sys.exit(0 if ok else 1)
