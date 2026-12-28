"""
Copy and comparison of nested dicts and lists (the content of a simulation).

copy.deepcopy and DeepDiff are very slow for large tables, here they are used only for unusual contents.
"""

import copy

from collections import Counter

from deepdiff import DeepDiff

_scalars = {int,float,str,bool,type(None)}

def copyTree(obj):
    """
    Copy of nested dicts and lists. Any other object is copied with copy.deepcopy
    """
    t = type(obj)
    if t in _scalars:
        return obj
    if t is list:
        return [x if type(x) in _scalars else copyTree(x) for x in obj]
    if t is dict:
        return {k:(v if type(v) in _scalars else copyTree(v)) for k,v in obj.items()}
    if isinstance(obj,(int,float,str)): #For example, numpy.float64
        return obj

    return copy.deepcopy(obj)

class _NotComparable(Exception):
    pass

def _key(obj,strict):
    """
    Hashable form of obj, two objects have the same key if they are equal up to the order of the lists.
    If strict, numbers of different type (1 and 1.0) are different.
    """
    if isinstance(obj,(list,tuple)):
        return ("list",frozenset(Counter([_key(x,strict) for x in obj]).items()))
    if isinstance(obj,dict):
        return ("dict",frozenset([(k,_key(v,strict)) for k,v in obj.items()]))

    try:
        hash(obj)
    except TypeError: #For example, numpy.ndarray
        raise _NotComparable
    if obj != obj: #NaN
        raise _NotComparable

    return (type(obj),obj) if strict else obj

def areEqual(a,b,exclude=[]):
    """
    Check if two entries are equal, up to the order of the lists. The keys in exclude are ignored
    """
    if exclude:
        a = {k:v for k,v in a.items() if k not in exclude}
        b = {k:v for k,v in b.items() if k not in exclude}

    try:
        if _key(a,True) == _key(b,True):
            return True
        if isinstance(a,list) and isinstance(b,list) and a and b:
            if {_key(x,False) for x in a}.isdisjoint([_key(x,False) for x in b]):
                return False #There are no common rows
    except _NotComparable:
        pass

    return not DeepDiff(a,b,ignore_order=True,report_repetition=True)

def compareTables(ref,new):
    """
    Compare the rows of two tables, up to their order and repetitions. 1 and 1.0 are the same value. It returns:

    "equal"       : same rows
    "newIsLarger" : all the rows of ref are in new, and new has more
    "refIsLarger" : all the rows of new are in ref, and ref has more
    "different"   : both have rows which are not in the other
    """

    try:
        refRows = {_key(x,False) for x in ref}
        newRows = {_key(x,False) for x in new}

        added   = not newRows <= refRows
        removed = not refRows <= newRows
    except _NotComparable:
        ddiff = DeepDiff(ref,new,ignore_order=True,report_repetition=True)

        changed = "values_changed" in ddiff
        added   = changed or len(ddiff.get("iterable_item_added",[]))   > 0
        removed = changed or len(ddiff.get("iterable_item_removed",[])) > 0

    if added and removed:
        return "different"
    if added:
        return "newIsLarger"
    if removed:
        return "refIsLarger"
    return "equal"
