"""Generate symmetric reduced-precision raw angular caches from exact replay."""
import argparse
from pathlib import Path


def main(source, out, bits):
    out.mkdir(parents=True,exist_ok=True)
    code = (source/"loupt_ws_tc.cuh").read_text()
    if bits==8:
        prefix = """#include <cuda_fp8.h>
__device__ __forceinline__ unsigned pack_tiny(unsigned a, unsigned b) {
    const unsigned short x = __nv_cvt_halfraw2_to_fp8x2(*reinterpret_cast<__half2_raw*>(&a), __NV_SATFINITE, __NV_E4M3);
    const unsigned short y = __nv_cvt_halfraw2_to_fp8x2(*reinterpret_cast<__half2_raw*>(&b), __NV_SATFINITE, __NV_E4M3);
    return unsigned(x) | (unsigned(y) << 16);
}
__device__ __forceinline__ unsigned unpack_tiny(unsigned short v) {
    const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(v, __NV_E4M3);
    return unsigned(h.x) | (unsigned(h.y) << 16);
}
"""
        code = prefix+code
    elif bits==12:
        # One quintet of exponent bits and six fraction bits. Four values use 48 bits.
        code = """__device__ __forceinline__ unsigned round12(unsigned a) {
    a &= 65535u;
    return (a + 7u + ((a >> 4) & 1u)) >> 4;
}
__device__ __forceinline__ uint2 pack12(unsigned a,unsigned b) {
    const unsigned p=round12(a),q=round12(a>>16),r=round12(b),s=round12(b>>16);
    return make_uint2(p | (q<<12) | (r<<24),(r>>8) | (s<<4));
}
__device__ __forceinline__ uint2 unpk12(unsigned a,unsigned b) {
    const unsigned p=a&4095,q=(a>>12)&4095,r=(a>>24)|((b&15)<<8),s=b>>4;
    return make_uint2((p<<4)|(q<<20),(r<<4)|(s<<20));
}
"""+code
    for order,harmonics in ((1,3),(2,5)):
        bank = f"PQ{order}_tc"
        idx = f"((size_t)tile_id * {harmonics} + m) * 32 + lane"
        old = f"reinterpret_cast<uint4*>({bank})[{idx}]\n                = make_uint4(ah[0], ah[1], al[0], al[1]);"
        new = (f"{bank}[{idx}] = make_uint2(ah[0], ah[1]);" if bits==16 else
               f"const unsigned tiny = pack_tiny(ah[0], ah[1]);\n"
               f"            reinterpret_cast<unsigned*>({bank})[{idx}] = tiny;\n"
               "            ah[0] = unpack_tiny(tiny); ah[1] = unpack_tiny(tiny >> 16);")
        if bits==12:
            group=f"((size_t)tile_id * {harmonics} + m)"
            new=(f"unsigned* group = reinterpret_cast<unsigned*>({bank}) + {group}*48;\n"
                 "            const uint2 p = pack12(ah[0],ah[1]); group[lane] = p.x;\n"
                 "            reinterpret_cast<unsigned short*>(group+32)[lane] = p.y;\n"
                 "            const uint2 h = unpk12(p.x,p.y); ah[0]=h.x; ah[1]=h.y;")
        assert code.count(old)==1
        code = code.replace(old,new+"\n            al[0] = al[1] = 0;")
        old = (f"const uint4 raw = __ldg(reinterpret_cast<const uint4*>({bank}) +\n"
               f"                                {idx});\n"
               "        const uint32_t ah[4] = {raw.x, raw.y, 0, 0}, al[4] = {raw.z, raw.w, 0, 0};")
        new = (f"const uint2 raw = __ldg({bank} + {idx});\n"
               "        const uint32_t ah[4] = {raw.x, raw.y, 0, 0}, al[4] = {};" if bits==16 else
               f"const unsigned raw = __ldg(reinterpret_cast<const unsigned*>({bank}) + {idx});\n"
               "        const uint32_t ah[4] = {unpack_tiny(raw), unpack_tiny(raw >> 16), 0, 0}, al[4] = {};")
        if bits==12:
            new=(f"const unsigned* group = reinterpret_cast<const unsigned*>({bank}) + {group}*48;\n"
                 "        const uint2 raw = unpk12(__ldg(group+lane),__ldg(reinterpret_cast<const unsigned short*>(group+32)+lane));\n"
                 "        const uint32_t ah[4] = {raw.x,raw.y,0,0}, al[4] = {};")
        assert code.count(old)==1
        code = code.replace(old,new)
    (out/"loupt_ws_tc.cuh").write_text(code)
    (out/"loupt_ws.cuh").write_bytes((source/"loupt_ws.cuh").read_bytes())
    (out/"replay.cu").write_text((source/"replay.cu").read_text().replace("EXACT_INPUT_CACHE",f"PACKED_INPUT_{bits}"))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("bits",type=int,choices=(8,12,16))
    a = p.parse_args()
    main(a.source,a.out,a.bits)
