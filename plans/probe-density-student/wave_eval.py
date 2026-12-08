"""Screen the saved high-accuracy Wave 15 fit at the same coordinates and MD settings."""
import json
import os
import subprocess
from packed_eval import OUT, DATA, ROOT, W, labelled_frames
import numpy as np


def main():
    v=DATA/"valid.xyz"
    models={"stock":ROOT/".tmp_o/design_rank4/engine/stock_probe","fp16":OUT/"packedwave/replay"}
    env=dict(os.environ,LOUPT_WS="1",LOUPT_WS_DG="2",LOUPT_WS_LITE="1")
    env.pop("LOUPT_WS_RANK4",None)
    weights=W/"water_wave15_deployed_fit.loupt"
    def invoke(tag,file,opts,args):
        x=subprocess.run([models[tag],"--train",file,"--load",weights,*args],env={**env,**opts},
                         stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=140)
        if x.returncode:raise RuntimeError(x.stdout[-3500:])
        if tag=="fp16":assert "WAVE_INPUT_FP16 forward" in x.stdout and "WAVE_INPUT_FP16 reverse" in x.stdout
        return x.stdout
    result={"screen":{},"md":[],"full":{},"nve":[]}
    def score(tag,path,split,ids=None):
        ss=0.; size=0
        for i,(n,target) in enumerate(labelled_frames(path)):
            if ids is not None and i not in ids:continue
            dump=OUT/f"wave_gate_{tag}_{split}_{i}.bin"
            if not dump.exists():
                invoke(tag,path,{"LOUPT_RANK4_FRAME":str(i),"LOUPT_RANK4_DUMP":str(dump)},
                       ["--bench","1,1,1","--bench-steps","0"])
            z=np.fromfile(dump,dtype="<f8")
            assert z.size==2+n*6
            err=z[2:2+3*n]-target
            ss+=err@err;size+=3*n
        if not np.isfinite(ss):
            raise RuntimeError(f"Nonfinite {split} force residual for {tag}.")
        return 1000*np.sqrt(ss/size)
    for tag in models:
        result["screen"][tag]=score(tag,v,"valid",{0,5,11,17,23,29})
    print(result["screen"],flush=True)
    if result["screen"]["fp16"]<result["screen"]["stock"]+.2:
        opts={"LOUPT_WS_"+k:str(v) for k,v in {"DM":1,"MD":1,"MD_STEPS":300,"MD_WARM":30,
              "MD_DT":1,"MD_GRAPH":1,"MD_GPUREB":1,"MD_LANES":4,"MD_PART":2,"MD_TEMP":300,
              "MD_SKIN":2.5,"MD_L2SKIN":.85,"MD_L1SKIN":.4}.items()}
        for i,tag in enumerate(["stock","fp16","fp16","stock"]):
            name=f"wave_md_{i}_{tag}"
            log=invoke(tag,v,opts,["--bench","8,8,8","--bench-steps","0","--name",name])
            (OUT/(name+".log")).write_text(log)
            row=json.loads(next(l for l in log.splitlines() if l.startswith("RESULT_WS_MD ")).split(" ",1)[1])
            result["md"].append({"tag":tag,**row})
            print(name,row["whole_md_ns"],flush=True)
        for split,path in (("valid",v),("test",DATA/"teacher-test.xyz"),("fresh",ROOT/".tmp_o/design_local/fresh/fresh96637.xyz")):
            result["full"][split]=score("fp16",path,split)
            print(split,result["full"][split],flush=True)
        for group,temp in (("target",300),("hot",450)):
            path=OUT/f"nve_{group}.xyz"
            for tag in models:
                name=f"wave_nve_{group}_{tag}"
                long_opts={**opts,"LOUPT_WS_MD_STEPS":"10000","LOUPT_WS_MD_TEMP":str(temp)}
                log=invoke(tag,path,long_opts,["--bench","2,2,2","--bench-steps","0","--name",name])
                (OUT/(name+".log")).write_text(log)
                row=json.loads(next(l for l in log.splitlines() if l.startswith("RESULT_WS_MD ")).split(" ",1)[1])
                result["nve"].append({"tag":tag,**row})
                print(name,row["dE_mev_pa"],flush=True)
    (OUT/"wave.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()
