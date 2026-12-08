"""Screen an FP16 input cache with eight radial functions on the Wave 15 student."""
import argparse
import shutil
from pathlib import Path


def main(source,out):
    out.mkdir(parents=True,exist_ok=True)
    h=(source/"loupt_ws_tc.cuh").read_text()
    old="= make_uint4(ah[0], ah[1], al[0], al[1]);"
    assert h.count(old)==2
    h=h.replace(old,"= make_uint4(ah[0], ah[1], ah[2], ah[3]);\n            al[0]=al[1]=al[2]=al[3]=0;")
    old="const uint32_t ah[4] = {raw.x, raw.y, 0, 0}, al[4] = {raw.z, raw.w, 0, 0};"
    assert h.count(old)==2
    h=h.replace(old,"const uint32_t ah[4] = {raw.x, raw.y, raw.z, raw.w}, al[4] = {};")
    h=h.replace("// NB4, two sender species. The upper eight inputs are structural zeros.",
                "// Sixteen live inputs from eight functions and two species.")
    (out/"loupt_ws_tc.cuh").write_text(h)
    shutil.copyfile(source/"loupt_ws.cuh",out/"loupt_ws.cuh")
    cpp=(source/"replay.cu").read_text()
    assert cpp.count("!x.W.basis_r2 && !x.W.l1_eqgate")==1
    cpp=cpp.replace("!x.W.basis_r2 && !x.W.l1_eqgate","!x.W.basis_r2 && x.W.l1_eqgate")
    cpp=cpp.replace("x.W.nb == 4","x.W.nb == 8")
    cpp=cpp.replace("true,4>","true,8>").replace("EXACT_INPUT_CACHE","WAVE_INPUT_FP16").replace("NB4 DG2","NB8 DG2")
    call="    replay_k_ws_l1_dG_tc_l2<"
    assert cpp.count(call)==1
    cpp=cpp.replace(call,"    k_ws_eqgate_bwd<32,true><<<x.b128,128,0,x.st>>>("
                    "x.Np,x.blkz,x.perm,x.Hh,x.dsend_q,x.dsend_vz,x.dVr,x.W,x.dHh);\n"+call)
    (out/"replay.cu").write_text(cpp)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("source",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args();main(a.source,a.out)
