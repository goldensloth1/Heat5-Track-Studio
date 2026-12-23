"""Paths into JSON documents: a list of keys (str for dicts, int for lists). MISSING = "no value here"."""
import copy


class _Missing:
    def __repr__(self):
        return "MISSING"

    def __bool__(self):
        return False


MISSING = _Missing()


class PathError(KeyError):
    pass


def get(doc, path):
    cur = doc
    for k in path:
        if isinstance(cur, dict):
            if k not in cur:
                return MISSING
            cur = cur[k]
        elif isinstance(cur, list):
            if not isinstance(k, int) or not -len(cur) <= k < len(cur):
                return MISSING
            cur = cur[k]
        else:
            return MISSING
    return cur


def _parent(doc, path):
    cur = doc
    for k in path[:-1]:
        if isinstance(cur, dict) and k in cur:
            cur = cur[k]
        elif isinstance(cur, list) and isinstance(k, int) and -len(cur) <= k < len(cur):
            cur = cur[k]
        else:
            raise PathError(f"no parent for {path!r} (stops at {k!r})")
    if not isinstance(cur, (dict, list)):
        raise PathError(f"parent of {path!r} is not a container")
    return cur


def put(doc, path, value):
    """Set (value) or delete (MISSING). path [] is not allowed here (whole documents are replaced by the caller)."""
    if not path:
        raise PathError("empty path")
    par, k = _parent(doc, path), path[-1]
    if isinstance(par, dict):
        if not isinstance(k, str):
            raise PathError(f"dict key must be a string: {k!r}")
        if value is MISSING:
            par.pop(k, None)
        else:
            par[k] = copy.deepcopy(value)
    else:
        if not isinstance(k, int):
            raise PathError(f"list index must be an int: {k!r}")
        if value is MISSING:
            # only the LAST item can be removed by index: then append (k == len) and remove-last are exact inverses, and
            # undo can never overwrite a shifted neighbour. Removing from the middle = set the whole list.
            if not par or k not in (len(par) - 1, -1):
                raise PathError(f"only the last item of a list can be removed by index (got {k} of {len(par)}); set the whole list")
            del par[k]
        elif k == len(par):
            par.append(copy.deepcopy(value))
        elif -len(par) <= k < len(par):
            par[k] = copy.deepcopy(value)
        else:
            raise PathError(f"index {k} out of range")
