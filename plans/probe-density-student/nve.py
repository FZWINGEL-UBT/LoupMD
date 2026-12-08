"""Compare 10 ps NVE endpoints on independent 300 K and 450 K seed geometries."""
import json
import re
from packed_eval import OUT, DATA, run


def main():
    cases=[]
    regimes=set()
    with (DATA/"valid.xyz").open("rb") as f:
        while raw:=f.readline():
            head=f.readline()
            body=b"".join(f.readline() for _ in range(int(raw)))
            group=re.search(rb" regime=(\w+)",head)[1].decode()
            if group in regimes:continue
            regimes.add(group)
            temp=float(re.search(rb" temperature_K=([^ ]+)",head)[1])
            fid=re.search(rb" frame_id=([^ ]+)",head)[1].decode()
            file=OUT/f"nve_{group}.xyz"
            file.write_bytes(raw+head+body)
            cases.append((file,group,temp,fid))
    epochs=[]
    for path,group,temp,fid in cases:
        for tag in ("stock","exact","packed16","packed12"):
            opts={"LOUPT_WS_"+k:str(v) for k,v in {"DM":1,"MD":1,"MD_STEPS":10000,"MD_WARM":30,
                  "MD_DT":1,"MD_GRAPH":1,"MD_GPUREB":1,"MD_LANES":4,"MD_PART":2,"MD_TEMP":temp,
                  "MD_SKIN":2.5,"MD_L2SKIN":.85,"MD_L1SKIN":.4}.items()}
            name=f"nve_{group}_{tag}"
            log=run(tag,path,opts,["--bench","2,2,2","--bench-steps","0","--name",name],OUT/(name+".log"))
            row=json.loads(next(l for l in log.splitlines() if l.startswith("RESULT_WS_MD ")).split(" ",1)[1])
            assert row["N"]==5184 and row["steps"]==10000
            epochs.append({"tag":tag,"frame_id":fid,**row})
            (OUT/"nve.json").write_text(json.dumps(epochs,indent=2)+"\n")
            print(name,row["T_end"],row["dE_mev_pa"],flush=True)


if __name__=="__main__":
    main()
