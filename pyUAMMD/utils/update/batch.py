import logging

from ..tables import copyTree

def getNumberOfBatches(sim,topologyKey,structureKey):
    """
    Number of batches in a simulation. If batchId is not given, there is only one
    """
    structure = sim[topologyKey][structureKey]
    if "batchId" not in structure["labels"]:
        return 1
    index = structure["labels"].index("batchId")
    return max([d[index] for d in structure["data"]],default=-1) + 1

def _typeKey(row,index):
    #(A,B) and (B,A) are the same pair
    return tuple(sorted([row[i] for i in index]))

def _areCompatible(ref,new,index):
    """
    Check if two type-dependent tables can be merged in a single one, i.e. they do not give different
    parameters for the same types.
    """
    refRows = {tuple(row[i] for i in index):row for row in ref}
    params  = [i for i in range(len(ref[0]) if ref else 0) if i not in index]

    for row in new:
        key = tuple(row[i] for i in index)
        refRow = refRows.get(key,refRows.get(key[::-1]))
        if refRow is not None and any(row[i] != refRow[i] for i in params):
            return False

    return True

def appendTypeTableBatch(name,entry,entry2app,modeOffset,nBatches2app,type_labels):
    """
    Append a type-dependent table (for example, the Lennard-Jones parameters of each pair of types) in batchId mode.

    If the parameters of the two tables do not conflict, a single table is shared by all the batches.
    Otherwise each batch has its own table, labeled with batchId. UAMMD-structured requires that all the batches
    (0,1,...) are present and have the same number of rows, then a batch is completed with the rows of the types
    it does not have, which are never used.
    """

    logger = logging.getLogger("pyUAMMD")

    def error(msg):
        msg = f"Force field entry \"{name}\": {msg}"
        logger.error(msg)
        raise Exception(msg)

    if "batchId" in entry2app["labels"]:
        error("batchId is already present in the simulation to append")

    isBatched = ("batchId" in entry["labels"])
    labels    = [l for l in entry["labels"] if l != "batchId"]

    if sorted(labels) != sorted(entry2app["labels"]):
        error(f"the labels are different, {labels} and {entry2app['labels']}")

    #Rows to append, with the order of the labels of the reference
    order = [entry2app["labels"].index(l) for l in labels]
    new   = [[copyTree(row[i]) for i in order] for row in entry2app["data"]]

    index = [i for i,l in enumerate(labels) if l in type_labels]

    if not isBatched:

        if _areCompatible(entry["data"],new,index):
            present = {tuple(row[i] for i in index) for row in entry["data"]}
            entry["data"].extend([row for row in new if tuple(row[i] for i in index) not in present])
            return

        if modeOffset == 0 or nBatches2app == 0:
            error("the parameters are different but one of the simulations has no particles")

        #From now on, each batch has its own table
        shared = entry["data"]
        entry["labels"].append("batchId")
        entry["data"] = [copyTree(row) + [b] for b in range(modeOffset) for row in shared]

    batchIndex = entry["labels"].index("batchId")

    def setBatch(row,batchId): #row without batchId
        row = copyTree(row)
        row.insert(batchIndex,batchId)
        return row

    #All the batches in the reference have the same types, looking at the first one is enough
    first = [row[:batchIndex] + row[batchIndex+1:] for row in entry["data"] if row[batchIndex] == 0]

    firstKeys = {_typeKey(row,index) for row in first}
    newKeys   = {_typeKey(row,index) for row in new}

    missingInRef = [row for row in new   if _typeKey(row,index) not in firstKeys]
    missingInNew = [row for row in first if _typeKey(row,index) not in newKeys]

    if len(first) + len(missingInRef) != len(new) + len(missingInNew):
        error("some pairs of types are given in both orders, (A,B) and (B,A), only in some of the simulations")

    if missingInRef:
        entry["data"].extend([setBatch(row,b) for b in range(modeOffset) for row in missingInRef])

    entry["data"].extend([setBatch(row,modeOffset+b) for b in range(nBatches2app) for row in new + missingInNew])
