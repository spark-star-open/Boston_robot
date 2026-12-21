"""Strict PLY vertex reader for the ASCII CAD and binary models_eval files.

OpenCV 5.1's loadPLYSimple returned corrupted float values for T-LESS's binary
models_eval files (no normals, followed by face elements).  That was caught by
finite-value checks, the affected formal attempt was discarded, and this
independent reader was added.  It only reads vertex records, which come first
in all official files used here, and validates format and byte counts.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

_SCALAR_DTYPES = {
    "char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1",
    "short": "i2", "int16": "i2", "ushort": "u2", "uint16": "u2",
    "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4",
    "float": "f4", "float32": "f4", "double": "f8", "float64": "f8",
}


def read_ply_vertices(path: str | Path, columns: tuple[str, ...] = ("x", "y", "z")) -> np.ndarray:
    path = Path(path)
    with path.open("rb") as f:
        header_lines: list[bytes] = []
        while True:
            line = f.readline()
            if not line:
                raise ValueError(f"{path}: no end_header")
            header_lines.append(line)
            if line.strip() == b"end_header":
                break
        data_offset = f.tell()
        body = f.read()
    fmt = None
    elements: list[dict] = []
    current = None
    for raw_line in header_lines[1:-1]:
        tok = raw_line.decode("ascii").strip().split()
        if not tok:
            continue
        if tok[0] == "format":
            fmt = tok[1]
        elif tok[0] == "comment":
            continue
        elif tok[0] == "element":
            current = {"name": tok[1], "count": int(tok[2]), "properties": []}
            elements.append(current)
        elif tok[0] == "property":
            if current is None:
                raise ValueError(f"{path}: property before element")
            if tok[1] == "list":
                current["properties"].append({"list": True, "count_type": tok[2], "type": tok[3], "name": tok[4]})
            else:
                current["properties"].append({"list": False, "type": tok[1], "name": tok[2]})
        elif tok[0] == "end_header":
            continue
        else:
            # Unknown metadata lines are harmless; data-bearing elements are
            # still parsed or explicitly rejected below.
            continue
    if not elements or elements[0]["name"] != "vertex":
        raise ValueError(f"{path}: expected vertex as first element")
    vertex = elements[0]
    names = [p["name"] for p in vertex["properties"]]
    if any(p["list"] for p in vertex["properties"]):
        raise ValueError(f"{path}: list property in vertex element is unsupported")
    missing = [c for c in columns if c not in names]
    if missing:
        raise ValueError(f"{path}: missing vertex columns {missing}; have {names}")
    if fmt == "ascii":
        text_lines = body.decode("ascii").splitlines()
        if len(text_lines) < vertex["count"]:
            raise ValueError(f"{path}: truncated ASCII vertices")
        table = np.array(
            [[float(tok) for tok in line.split()] for line in text_lines[: vertex["count"]]],
            dtype=np.float64,
        )
        if table.shape[1] != len(names):
            raise ValueError(f"{path}: ASCII vertex column count mismatch")
        out = table[:, [names.index(c) for c in columns]]
    elif fmt in ("binary_little_endian", "binary_big_endian"):
        endian = "<" if fmt == "binary_little_endian" else ">"
        dtype = np.dtype([
            (p["name"], endian + _SCALAR_DTYPES[p["type"]]) for p in vertex["properties"]
        ])
        nbytes = dtype.itemsize * vertex["count"]
        if len(body) < nbytes:
            raise ValueError(f"{path}: truncated binary vertex block")
        arr = np.frombuffer(body, dtype=dtype, count=vertex["count"], offset=0)
        out = np.column_stack([arr[c].astype(np.float64) for c in columns])
    else:
        raise ValueError(f"{path}: unsupported PLY format {fmt!r}")
    if not np.isfinite(out).all():
        raise ValueError(f"{path}: non-finite vertex values")
    return np.ascontiguousarray(out, dtype=np.float64)
