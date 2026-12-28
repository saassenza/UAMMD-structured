#!/usr/bin/env python3
"""Check restartBackup, for traj.lammpstrj and traj.dcd: (1) the restart continued the file instead of
overwriting it; (2) it started at step 1000 and wrote the frames up to step 1900; (3) every frame follows the
exact solution r(n) = r0 + (r(0)-r0) (1 - 2 K dt)^n. In dimers_cut the last DCD frame of the first run was cut
before the restart, so only that frame may be missing. Python standard library only."""
import struct, sys
from generate import sim, R0, K, DT, NDIM
r_ini = [abs(sim["state"]["data"][2*d+1][1][2] - sim["state"]["data"][2*d][1][2]) for d in range(NDIM)]
N = 2 * NDIM

def frames_lammpstrj(path):                       # [(step, z of every particle)]
    lines = open(path).read().split("\n")
    out, i = [], 0
    while i < len(lines) and lines[i].startswith("ITEM: TIMESTEP"):
        out.append((round(float(lines[i + 1])), [float(l.split()[4]) for l in lines[i + 9:i + 9 + N]]))
        i += 9 + N
    return out

def frames_dcd(path):                             # [z of every particle]; checks the whole file structure
    b = open(path, "rb").read()
    n_header, n_part = struct.unpack("<i", b[8:12])[0], struct.unpack("<i", b[268:272])[0]
    size = 3 * (8 + 4 * N)
    assert n_part == N, "wrong number of particles in the header"
    assert (len(b) - 276) % size == 0, "the file has an incomplete frame or extra bytes"
    out = []
    for p in range(276, len(b), size):
        for c in range(3):
            q = p + c * (8 + 4 * N)
            assert struct.unpack("<i", b[q:q+4]) == struct.unpack("<i", b[q+4+4*N:q+8+4*N]) == (4 * N,), "misaligned frame"
        out.append(struct.unpack("<%df" % N, b[q+4:q+4+4*N]))
    assert n_header == len(out), "the header says %d frames, the file has %d" % (n_header, len(out))
    return out

def deviation(steps, zs):
    return max(abs(abs(z[2*d+1] - z[2*d]) - (R0 + (r_ini[d] - R0) * (1 - 2*K*DT) ** t)) for t, z in zip(steps, zs) for d in range(NDIM))

all_ok = True
def report(text, ok):
    global all_ok
    all_ok = all_ok and ok
    print("  %-62s %s" % (text, "PASS" if ok else "FAIL"))

for case in ("dimers", "dimers_cut"):
    print("case", case)
    C = "cases/" + case + "/"
    before, after = list(range(0, 2000, 100)), list(range(1000, 2000, 100))
    try:
        first, both = open(C + "first/traj.lammpstrj").read(), open(C + "traj.lammpstrj").read()
        report("lammpstrj: continued after the restart", both.startswith(first) and len(both) > len(first))
        f = frames_lammpstrj(C + "traj.lammpstrj")
        report("lammpstrj: steps 0-1900, then 1000-1900", [t for t, _ in f] == before + after)
        dev = deviation([t for t, _ in f], [z for _, z in f])
        report("lammpstrj: max deviation from the exact solution %.1e" % dev, dev < 2e-3)
        z = frames_dcd(C + "traj.dcd")
        steps = (before[:-1] if case == "dimers_cut" else before) + after
        report("dcd: %d frames (expected %d), structure and header correct" % (len(z), len(steps)), len(z) == len(steps))
        dev = deviation(steps, z) if len(z) == len(steps) else float("inf")
        report("dcd: max deviation from the exact solution %.1e" % dev, dev < 2e-3)
    except (OSError, AssertionError) as e:
        report("%s" % e, False)
print("restartBackup check:", "ALL PASSED" if all_ok else "FAILED")
sys.exit(0 if all_ok else 1)
