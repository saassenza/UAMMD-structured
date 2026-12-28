# Merging of simulations with different type-dependent parameters in a set (pyUAMMD, no GPU needed).
# The merged tables are read with the rules of UAMMD-structured (CheckDataConsistency.cu, PairParameterHandler.cuh),
# then the parameters seen by each batch must be the ones of the simulation alone.
# Usage: python test.py    (exit code 0 if all passed)
import sys, copy, random, logging
import pyUAMMD
from pyUAMMD.utils.merging.merging import mergeSimulationsSet
logging.getLogger("pyUAMMD").setLevel(logging.CRITICAL)

def table(types,eps):
    return [[a,b,eps,1.0+0.1*(ord(a)+ord(b)-130)] for a in types for b in types]

def simulation(types,eps,charge=0.0,rows=None):
    return pyUAMMD.simulation({
        "global":{"types":{"type":["Types","Basic"],"labels":["name","mass","radius","charge"],
                           "data":[[t,1.0,1.0,charge] for t in types]}},
        "state":{"labels":["id","position"],"data":[[i,[0.0,0.0,float(i)]] for i in range(len(types))]},
        "topology":{"structure":{"labels":["id","type"],"data":[[i,t] for i,t in enumerate(types)]},
                    "forceField":{"lj":{"type":["NonBonded","LennardJonesType1"],"parameters":{"cutOffFactor":2.5},
                                        "labels":["name_i","name_j","epsilon","sigma"],
                                        "data":table(types,eps) if rows is None else rows}}}})

def lookup(entry,batch,a,b):
    """Parameters used by UAMMD-structured for the pair of types a,b in a batch (symmetric potential)"""
    found = None
    for row in entry["data"]:
        r = dict(zip(entry["labels"],row))
        if r.get("batchId",batch) == batch and (r["name_i"],r["name_j"]) in [(a,b),(b,a)]:
            found = (r["epsilon"],r["sigma"]) #The last one overwrites the previous ones
    return found

def check(sims):
    """Returns the list of problems"""
    alone  = [copy.deepcopy(s.sim) for s in sims]
    merged = mergeSimulationsSet(sims)
    entry  = merged["topology"]["forceField"]["lj"]
    if "batchId" in entry["labels"]:
        ids = [r[entry["labels"].index("batchId")] for r in entry["data"]]
        if set(ids) != set(range(len(sims))):
            return [f"UAMMD-structured stops: batches in the table {sorted(set(ids))}, simulations {len(sims)}"]
        if len({ids.count(b) for b in set(ids)}) != 1:
            return ["UAMMD-structured stops: different number of rows"]
    keys = [tuple(r[i] for i,l in enumerate(entry["labels"]) if l in ["name_i","name_j","batchId"]) for r in entry["data"]]
    if len(set(keys)) != len(keys):
        return ["UAMMD-structured stops: repeated pair"]
    problems = []
    for n,s in enumerate(alone):
        ff = s["topology"]["forceField"]["lj"]; types = [t for _,t in s["topology"]["structure"]["data"]]
        for a in types:
            for b in types:
                if lookup(entry,n,a,b) != lookup(ff,0,a,b):
                    problems.append(f"simulation {n}, pair {a}-{b}: {lookup(entry,n,a,b)} instead of {lookup(ff,0,a,b)}")
    return problems

nFailed = 0
def report(name,problems):
    global nFailed
    nFailed += len(problems) > 0
    print(f"{'FAILED' if problems else 'passed'}  {name}" + (f"  ({problems[0]})" if problems else ""))

##########################  1. SETS OF SIMULATIONS (types and epsilon of each one)
cases = {"same table":                         [("AB",1.0)]*4,
         "different tables":                   [("AB",1.0),("AB",2.0)],
         "different table after equal ones":   [("AB",1.0)]*3+[("AB",2.0)],
         "equal tables after a different one": [("AB",1.0)]*4+[("AB",2.0)]*4,
         "back to the first table":            [("AB",1.0),("AB",2.0),("AB",1.0),("AB",3.0),("AB",2.0)],
         "different types, same parameters":   [("AB",1.0),("BC",1.0),("CD",1.0)],
         "different types and parameters":     [("AB",1.0),("ABC",1.0),("BD",2.0),("A",3.0),("ABCDE",1.0)]}
for name,case in cases.items():
    report(name,check([simulation(*c) for c in case]))

report("pairs given in one order only",check([simulation("AB",1.0,rows=[["A","A",1.0,1.0],["A","B",1.0,1.0],["B","B",1.0,1.0]]),
                                              simulation("AB",2.0,rows=[["A","A",2.0,1.0],["B","A",2.0,1.0],["B","B",2.0,1.0]])]))

##########################  2. RANDOM SETS
rng = random.Random(1); problems = []
for _ in range(400):
    problems += check([simulation("".join(sorted(rng.sample("ABCDE",rng.randint(1,4)))),rng.choice([1.0,1.0,2.0])) for _ in range(rng.randint(2,7))])
report("400 random sets",problems)

##########################  3. MERGING ALREADY MERGED SIMULATIONS
a = mergeSimulationsSet([simulation("AB",1.0) for _ in range(2)]); b = mergeSimulationsSet([simulation("AB",2.0) for _ in range(3)])
a.append(b,mode="batchId"); e = a["topology"]["forceField"]["lj"]
got = [lookup(e,n,"A","B")[0] if lookup(e,n,"A","B") else None for n in range(5)]
report("merged simulations",[] if got == [1.0]*2+[2.0]*3 else [f"epsilon {got}"])

##########################  4. SAME TYPE NAME, DIFFERENT PROPERTIES
try:
    mergeSimulationsSet([simulation("AB",1.0,0.0),simulation("AB",1.0,0.5)])
    report("same type with different charge",["it must be refused"])
except Exception as ex:
    report("same type with different charge",[] if "Type \"A\"" in str(ex) and "charge: 0.0 and 0.5" in str(ex) else [str(ex)])

print("ALL PASSED" if nFailed == 0 else f"{nFailed} FAILED")
sys.exit(nFailed > 0)
