"""Compare all retained states in a single timing block, plus the 12-bit precision screen."""
import json
import os
import subprocess

from packed_eval import DATA, OUT, ROOT, W, run, score


def main():
    v=DATA/"valid.xyz"
    ids=[0,5,11,17,23,29]
    newtag="packed12"
    a,b=(score(z,"valid",v,ids) for z in ("exact",newtag))
    print("screen exact/fp12",a,b,flush=True)
    result={"screen_exact":a,"screen_fp12":b,"frames":ids,"md":[],"full":{}}
    tags=["anchor","stock","exact","packed16"]
    if b<=a+1.05:tags.append(newtag)
    opts={"LOUPT_WS_"+k:str(v) for k,v in {"DM":1,"MD":1,"MD_STEPS":300,"MD_WARM":30,
          "MD_DT":1,"MD_GRAPH":1,"MD_GPUREB":1,"MD_LANES":4,"MD_PART":2,"MD_TEMP":300,
          "MD_SKIN":2.5,"MD_L2SKIN":.85,"MD_L1SKIN":.4}.items()}
    for i,tag in enumerate(tags+tags[::-1]):
        label=f"final_{i}_{tag}"
        log=run(tag,v,opts,["--bench","8,8,8","--bench-steps","0","--name",label],OUT/(label+".log"))
        row=json.loads(next(l for l in log.splitlines() if l.startswith("RESULT_WS_MD ")).split(" ",1)[1])
        assert row["N"]==331776 and row["steps"]==300 and row["n_outer"]>0
        result["md"].append({"tag":tag,**row})
        print("md",i,tag,row["whole_md_ns"],flush=True)
    if newtag in tags:
        for split,path in (("valid",v),("test",DATA/"teacher-test.xyz"),
                            ("fresh",ROOT/".tmp_o/design_local/fresh/fresh96637.xyz"),("close",DATA/"close_test.xyz")):
            result["full"][split]=score(newtag,split,path,None)
            print(newtag,split,result["full"][split],flush=True)
    fn=OUT/"precision-comparison.json"
    fn.write_text(json.dumps(result,indent=2)+"\n")
    sanitizer=os.environ.get("SANITIZER","/usr/local/cuda/bin/compute-sanitizer")
    for tag in [t for t in tags if t.startswith("packed")]:
        cmd=[sanitizer,"--tool","memcheck","--error-exitcode","4",str(OUT/tag/"replay"),"--train",str(v),
             "--load",str(W/"water_radial4_calibrated_table.loupt"),"--bench","1,1,1","--bench-steps","1"]
        env=dict(os.environ,LOUPT_WS="1",LOUPT_WS_LITE="1",LOUPT_WS_DG="2",
                 LOUPT_WS_RANK4=str(W/"water_radial4_basis.txt"))
        with (OUT/(tag+"_memcheck.log")).open("w") as f:subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)


if __name__=="__main__":
    main()
