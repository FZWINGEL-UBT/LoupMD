"""Fold the trained shared rank-four model into ordinary NB8 or NB4 plus a basis table."""
import argparse
from pathlib import Path
import numpy as np


def read(path):
    rows = path.read_text().splitlines()
    si = next(i for i,s in enumerate(rows) if s.startswith("slots "))
    pi = next(i for i,s in enumerate(rows) if s.startswith("params "))
    ns = int(rows[si].split()[1])
    values = np.array(rows[pi+1:], dtype=float)
    assert values.size == int(rows[pi].split()[1])
    slots = {}
    for row in rows[si+1:si+1+ns]:
        name,off,nr,nc = row.split()
        off,nr,nc = map(int,(off,nr,nc))
        slots[name] = values[off:off+nr*nc].reshape(nr,nc)
    return rows[:si], rows[si+1+ns:pi], slots


def main(source, output):
    header, rest, slots = read(source)
    wr = slots.pop("Wr").reshape(4,4,8)
    np.testing.assert_array_equal(wr, np.repeat(wr[:1], 4, axis=0))
    basis = wr[0]
    np.savetxt(output/"basis.txt",basis,fmt="%.17g")
    for dense in (True,False):
        opts = [s for s in header if not s.startswith("radrank ")]
        opts[opts.index("opt rad_rank 4")] = "opt rad_rank 0"
        if not dense:
            for h in ("nb 8", "opt nb 8"):
                opts[opts.index(h)] = h[:-1]+"4"
        lines, values = opts+[f"slots {len(slots)}"], []
        for name,arr in slots.items():
            if dense and name in ("C1_0","C1_1","C1_2"):
                arr = np.einsum("rn,prc->pnc", basis, arr.reshape(4,4,16)).reshape(32,16)
            lines.append(f"{name} {len(values)} {arr.shape[0]} {arr.shape[1]}")
            values.extend(arr.ravel())
        lines += rest+[f"params {len(values)}"]+[f"{v:.17g}" for v in values]
        name = "dense.loupt" if dense else "table4.loupt"
        (output/name).write_text("\n".join(lines)+"\n", encoding="utf-8", newline="\n")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source",type=Path)
    ap.add_argument("output",type=Path)
    a=ap.parse_args()
    a.output.mkdir(exist_ok=True,parents=True)
    main(a.source,a.output)
