"""Export the native linear readout normal equations for force-aware grouped head pruning."""
import re
import os
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[4]
proj=ROOT
lab=Path(os.environ.get("LOUPT_PRUNE_WORK",ROOT/".tmp_o/design_local"))
src=proj/"src/train/loupt/loupt.cu"
out=lab/"prune"
out.mkdir(parents=True,exist_ok=True)
s=src.read_text(encoding="utf-8")
mark="        const double mu = 1e-10 * trN / std::max(1, nl);"
assert s.count(mark)==1
extra=r'''
        if (const char* path = std::getenv("LOUPT_PRUNE_NORMAL")) {
            std::FILE* out = std::fopen(path, "wb");
            if (!out) die("cannot write normal matrix", path);
            if (std::fwrite(&nl, sizeof(nl), 1, out) != 1
                || std::fwrite(lin.data(), sizeof(long), nl, out) != (size_t)nl
                || std::fwrite(b.data(), sizeof(double), nl, out) != (size_t)nl
                || std::fwrite(N.data(), sizeof(double), (size_t)nl*nl, out) != (size_t)nl*nl
                || std::fclose(out)) die("incomplete normal matrix", path);
            upx(x);
            return;
        }
'''
(out/"prune.cu").write_text(s.replace(mark,extra+mark),encoding="utf-8",newline="\n")
records={}
with (proj/".tmp_o/ws_hub/water_data/train_aug.xyz").open("rb") as f:
    while line:=f.readline():
        head=f.readline()
        group=re.search(rb' regime=(\w+)',head)[1].decode()
        records.setdefault(group,[]).append(line+head+b"".join(f.readline() for _ in range(int(line))))
with (out/"screen.xyz").open("wb") as f:
    for group,n in (("target",18),("hot",10),("close",8)):
        rows=records[group]
        for i in np.linspace(0,len(rows)-1,n,dtype=int):
            f.write(rows[i])
