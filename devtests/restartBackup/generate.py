#!/usr/bin/env python3
"""Generate the restartBackup test: 20 harmonic dimers relaxing without noise (Brownian, T = 0).
Backup every 1000 steps, 2000 steps in total. run_devtests.sh runs the input, keeps a copy of the
outputs in first/, and then runs backup.json (last written at step 1000)."""
import json, math
R0, K, DT, STEPS = 2.0, 0.0005, 1.0, 2000
NDIM = 20
state, bonds, struct = [], [], []
for d in range(NDIM):
    r = 3.0 + 0.25 * d
    x = -40.0 + 4.0 * d
    state += [[2 * d, [x, 0.0, -r / 2]], [2 * d + 1, [x, 0.0, r / 2]]]
    struct += [[2 * d, "A"], [2 * d + 1, "A"]]
    bonds.append([2 * d, 2 * d + 1, K, R0])
sim = {
 "system": {"info": {"type": ["Simulation", "Information"], "parameters": {"name": "restartBackup", "seed": 1234}},
            "backup": {"type": ["Simulation", "Backup"], "parameters": {"backupFilePath": "backup", "backupIntervalStep": 1000}}},
 "global": {"units": {"type": ["Units", "None"]},
            "types": {"type": ["Types", "Basic"], "labels": ["name", "mass", "radius", "charge"], "data": [["A", 1.0, 1.0, 0.0]]},
            "ensemble": {"type": ["Ensemble", "NVT"], "labels": ["box", "temperature"], "data": [[[100.0, 100.0, 100.0], 0.0]]}},
 # viscosity 1/(6 pi) and radius 1: mobility 1
 "integrator": {"bd": {"type": ["Brownian", "EulerMaruyama"], "parameters": {"timeStep": DT, "viscosity": 1 / (6 * math.pi)}},
                "schedule": {"type": ["Schedule", "Integrator"], "labels": ["order", "integrator", "steps"], "data": [[1, "bd", STEPS]]}},
 "state": {"labels": ["id", "position"], "data": state},
 "topology": {"structure": {"labels": ["id", "type"], "data": struct},
              "forceField": {"bonds": {"type": ["Bond2", "Harmonic"], "parameters": {}, "labels": ["id_i", "id_j", "K", "r0"], "data": bonds}}},
 "simulationStep": {"traj": {"type": ["WriteStep", "WriteStep"],
                             "parameters": {"intervalStep": 100, "outputFilePath": "traj", "outputFormat": "lammpstrj", "pbc": False}},
                    "trajDCD": {"type": ["WriteStep", "WriteStep"],
                                "parameters": {"intervalStep": 100, "outputFilePath": "traj", "outputFormat": "dcd", "pbc": False}}}}
if __name__ == "__main__":
    for case in ("dimers", "dimers_cut"):
        with open("cases/" + case + "/simulation.json", "w") as f:
            json.dump(sim, f, indent=1)
