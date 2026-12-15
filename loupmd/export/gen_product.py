"""The product kernels' CUDA source (JIT_DESIGN.md stage 3): one factored symmetric contraction (FastMACE's
sc_factored program) as gprod_fwd / bwd / fwdc / bwdc and, for lmax_out 0, the fused readouts gprod_ro1(s|c)_fused.

codegen/gen_generic.py compiles the products of the build's models into the library; loupmd/export/generic.py stores
the same source in each bundle, so a model outside that set is compiled at load by NVRTC (src/generic.cu). Importing
this module changes no environment variables (gen_generic.py hides the GPU; the exporter must not).
"""
from __future__ import annotations

from collections import defaultdict
import struct


# Verified signatures eligible for library-internal lab product variants:
# - LAB_PRODUCT_SIGS (Plan 1C, lmax_out=0): unit-seed + gradient-first Euler ro1_fused (ae0a447b65f4fcd4).
# - LAB_SO3_SIGS (SO(3) block collapse, lmax_out=1,2): Q11/Q22/Q33 + T(x3) + M(q) fwd/bwd/bwd_h2
#   for dd662f9d3a2b5b2b (29 feats, L=1) and 00dc9085957f7969 (49 feats, L=2).
LAB_PRODUCT_SIGS = frozenset({"ae0a447b65f4fcd4"})
LAB_SO3_SIGS = frozenset({"dd662f9d3a2b5b2b", "00dc9085957f7969"})


def _f32_hex(val: float) -> str:
    return struct.unpack("<f", struct.pack("<f", float(val)))[0].hex() + "f"


def _ptr_args(prefix, ls, const=True):
    q = "const float* __restrict__" if const else "float* __restrict__"
    return ", ".join(f"{q} {prefix}{l}" for l in ls)


# ----------------------------------------------------------------------------------------------- products
def _ssa(lines, i, op):
    from loupmd.export._fastmace import sc_factored

    sc_factored._emit_node(lines, i, op)


def _half_variant(lines, stores, old_name, new_name):
    """A copy of a kernel's lines named new_name whose dm stores write two binary16 panels (LOUP_W2T_HALF).

    stores: (line index, l, index expression, value expression) of every dm{l} store in lines. The panels of degree
    l's gradient take dm{l}'s own buffer: N (2l + 1) C halves of the rounded value, then as many of its amplified
    correction (loup_store_h2 in the library's generated source, src/generated_generic.cu)."""
    out = list(lines)
    hits = [i for i, t in enumerate(out) if old_name + "(" in t]
    assert len(hits) == 1, (old_name, hits)
    out[hits[0]] = out[hits[0]].replace(old_name + "(", new_name + "(")
    for i, l, idx, val in stores:
        s = out[i]
        key = f"dm{l}["
        pos = s.find(key)
        assert pos >= 0, s
        out[i] = f"{s[:pos]}loup_store_h2(dm{l}, {idx}, (int64_t)N * {2 * l + 1} * C, {val});"
    return out


def emit_product(sig, prog, feats, sh, dm_half=False, lab_variants=False):
    """The product's kernels' source and lmax_out. dm_half (the library's build only, never a bundle's source): also
    gprod_bwd_h2 and, for lmax_out 0, gprod_ro1_fused_h2, the same kernels storing the input gradients as the two
    binary16 panels of the reverse W_2 GEMMs (src/hgemm2.cu). lab_variants (library build only): also emit the Plan 1C
    unit-seed and gradient-first Euler variants of gprod_ro1_fused for verified signatures in LAB_PRODUCT_SIGS."""
    from loupmd.export._fastmace import sc_factored

    _expr, _literal = sc_factored._expr, sc_factored._literal

    seg_in, seg_w, seg_out, _ = sh
    assert seg_in == 16, seg_in
    lo = int(round(seg_out ** 0.5)) - 1
    assert (lo + 1) ** 2 == seg_out
    roots = [u for f in feats for u in (f or {}).values() if u is not None]
    used = prog.used(roots)
    head = [
        "  const int a = blockIdx.x, c = blockIdx.y * blockDim.x + threadIdx.x;",
        "  const bool active = c < C;",
        "  const float s = D ? 1.0f / (D[a] + 1.0f) : 1.0f;",
        "  const float* wr = w + (int64_t)sp[a] * w_stride + c;",
    ]
    loads = []
    for l in range(4):
        for m in range(2 * l + 1):
            loads.append(f"  const float x{l * l + m} = __ldg(m{l} + ((int64_t)a * {2 * l + 1} + {m}) * C + c) * s;")
    loads_g = []
    for l in range(4):
        for m in range(2 * l + 1):
            loads_g.append(f"  const float x{l * l + m} = active ? __ldg(m{l} + ((int64_t)a * {2 * l + 1} + {m}) * C + c) * s : 0.0f;")
    args_in = "int N, int C, " + _ptr_args("m", range(4)) + \
        ", const float* __restrict__ D, const float* __restrict__ w, int64_t w_stride, const int* __restrict__ sp"
    # S100: ro_w / energy (nullable): a folded linear readout of y0 (S73's energy target), E += sum_a y0[a] . ro_w in
    # double, one atomic per block; the backward adds its gradient seed (gseed = ro_w) to g0 at load, so no kernel
    # writes the seed into the upstream gradient buffer.
    F = [f'extern "C" __global__ void __launch_bounds__(128) gprod_fwd_{sig}(',
         f"    {args_in}, {_ptr_args('y', range(lo + 1), const=False)},",
         "    const float* __restrict__ ro_w, double* __restrict__ energy) {"] + head
    F.append("  float " + ", ".join(f"o{cc} = 0.0f" for cc in range(seg_out)) + ";")
    F.append("  if (active) {")
    F += loads
    for i in used:
        _ssa(F, i, prog.nodes[i])
    for b, f in enumerate(feats):
        items = [(cc, u) for cc, u in sorted((f or {}).items()) if u is not None]
        if items:
            F.append(f"  {{ const float wb = __ldg(wr + {b} * C);")
            F += [f"    o{cc} = fmaf(wb, {_expr(u)}, o{cc});" for cc, u in items]
            F.append("  }")
    for l in range(lo + 1):
        for m in range(2 * l + 1):
            F.append(f"  y{l}[((int64_t)a * {2 * l + 1} + {m}) * C + c] = o{l * l + m};")
    F.append("  }")
    F += ["  if (ro_w) {",
          "    double e = active ? (double)o0 * (double)__ldg(ro_w + c) : 0.0;",
          "    #pragma unroll",
          "    for (int off = 16; off > 0; off >>= 1) e += loup_shfl_xor32(e, off);",
          "    __shared__ double s_e[4];",
          "    if ((threadIdx.x & 31) == 0) s_e[threadIdx.x >> 5] = e;",
          "    __syncthreads();",
          "    if (threadIdx.x == 0) {",
          "      double t = 0.0;",
          "      for (int i = 0; i < (int)(blockDim.x >> 5); ++i) t += s_e[i];",
          "      atomicAdd(energy, t);",
          "    }",
          "  }",
          "}"]

    B = [f'extern "C" __global__ void __launch_bounds__(128) gprod_bwd_{sig}(',
         f"    {args_in}, {_ptr_args('gin', range(lo + 1))},",
         f"    {_ptr_args('dm', range(4), const=False)}, float* __restrict__ dD, const float* __restrict__ gseed) {{"] + \
        head + ["  float dot = 0.0f;", "  if (active) {"] + loads
    for l in range(lo + 1):
        for m in range(2 * l + 1):
            seed = " + (gseed ? __ldg(gseed + c) : 0.0f)" if l == 0 else ""
            B.append(f"  const float g{l * l + m} = __ldg(gin{l} + ((int64_t)a * {2 * l + 1} + {m}) * C + c){seed};")
    for i in used:
        _ssa(B, i, prog.nodes[i])
    adj = {}

    def add(u, ab):
        name = f"d{_expr(u)}"
        a_, b_ = ab
        if u in adj:
            B.append(f"  {name} = fmaf({a_}, {b_}, {name});")
        else:
            B.append(f"  float {name} = {a_} * {b_};")
        adj[u] = name

    for b, f in enumerate(feats):
        items = [(cc, u) for cc, u in sorted((f or {}).items()) if u is not None]
        if not items:
            continue
        B.append(f"  const float w{b} = __ldg(wr + {b} * C);")
        for cc, u in items:
            add(u, (f"w{b}", f"g{cc}"))
    for i in reversed(used):
        if i not in adj:
            continue
        op, da = prog.nodes[i], adj[i]
        if op[0] == "mul":
            add(op[1], (da, _expr(op[2])))
            add(op[2], (da, _expr(op[1])))
        elif op[0] == "lin":
            for cc, u in op[1]:
                add(u, (_literal(cc), da))
        else:
            for a_, b_ in op[1]:
                add(a_, (da, _expr(b_)))
                add(b_, (da, _expr(a_)))
    b_stores = []
    for l in range(4):
        for m in range(2 * l + 1):
            i = l * l + m
            dx = adj.get(-1 - i, "0.0f")
            B.append(f"  dot = fmaf({dx}, x{i}, dot);")
            b_stores.append((len(B), l, f"((int64_t)a * {2 * l + 1} + {m}) * C + c", f"{dx} * s"))
            B.append(f"  dm{l}[((int64_t)a * {2 * l + 1} + {m}) * C + c] = {dx} * s;")
    B += ["  }",
          "  if (dD) {",
          "    #pragma unroll",
          "    for (int off = 16; off > 0; off >>= 1) dot += loup_shfl_xor32(dot, off);",
          "    if ((threadIdx.x & 31) == 0) atomicAdd(dD + a, -s * dot);",
          "  }",
          "}"]
    # S130 / S132: compact channels (GenericLayer::lin_compact): the angular thread at compact position c reads degree
    # l >= 1 at its column pos[(l - 1) n_ang + c] of that degree's compact projection (-1: the channel's projection
    # column is exactly zero there, so is the input), degree 0 at position c; the feature weights w{b} at position c;
    # the adjoint seeded with g{cc}. Scalar-only positions run the S127 program (x1..x15 = 0 propagated).
    ops_s, used_s, feats_s = _scalar_prune(prog, feats)
    full_ops = dict(enumerate(prog.nodes))

    def cload_lines(w0):  # the widths are wl1..wl3, not w1..w3: the program's feature weights are w{b}
        out = ["    const int p1 = pos[c], p2 = pos[n_ang + c], p3 = pos[2 * n_ang + c];",
               f"    const float x0 = __ldg(m0 + (int64_t)a * {w0} + c) * s;"]
        for l in range(1, 4):
            for m in range(2 * l + 1):
                out.append(f"    const float x{l * l + m} = p{l} >= 0 ? "
                           f"__ldg(m{l} + ((int64_t)a * {2 * l + 1} + {m}) * wl{l} + p{l}) * s : 0.0f;")
        return out

    def wloads(dst, fs):
        for b, f in enumerate(fs):
            if any(u is not None for u in (f or {}).values()):
                dst.append(f"    const float w{b} = __ldg(wr + {b} * C);")

    def adjoint(dst, ops, ids, fs):
        adj = {}

        def add(u, ab):
            name = f"d{_expr(u)}"
            if u in adj:
                dst.append(f"    {name} = fmaf({ab[0]}, {ab[1]}, {name});")
            else:
                dst.append(f"    float {name} = {ab[0]} * {ab[1]};")
            adj[u] = name

        for b, f in enumerate(fs):
            for cc, u in sorted((f or {}).items()):
                if u is not None:
                    add(u, (f"w{b}", f"g{cc}"))
        for i in reversed(ids):
            if i not in adj:
                continue
            op, da = ops[i], adj[i]
            if op[0] == "mul":
                add(op[1], (da, _expr(op[2])))
                add(op[2], (da, _expr(op[1])))
            elif op[0] == "lin":
                for cc, u in op[1]:
                    add(u, (_literal(cc), da))
            else:
                for a_, b_ in op[1]:
                    add(a_, (da, _expr(b_)))
                    add(b_, (da, _expr(a_)))
        return adj

    # S132: the forward / backward products on compact channels of a non-terminal layer. The thread at compact position
    # c (angular first, then scalar-only, then the dead channels: no live input or no product weight) runs the full
    # program, the S127 program or nothing, and writes the outputs of channel oc = order[c] (zero for a dead one) in
    # the dense layout, so every consumer keeps its weights; the feature weights come permuted (position c's row). The
    # backward reads the dense output gradient of oc and writes the compact input gradient at the angular thread's
    # columns (degree l >= 1) and position c (degree 0); the pad columns stay zero from allocation.
    args_c = ("int N, int C, int kept, int n_ang, int wl0, int wl1, int wl2, int wl3, const int* __restrict__ order, "
              "const int* __restrict__ pos, " + _ptr_args("m", range(4)) +
              ", const float* __restrict__ D, const float* __restrict__ w, int64_t w_stride, const int* __restrict__ sp")
    head_c = [
        "  const int a = blockIdx.x, c = blockIdx.y * blockDim.x + threadIdx.x;",
        "  const bool active = c < C;",
        "  const int oc = active ? order[c] : 0;",
        "  const float s = D ? 1.0f / (D[a] + 1.0f) : 1.0f;",
        "  const float* wr = w + (int64_t)sp[a] * w_stride + c;",
    ]
    FC = [f'extern "C" __global__ void __launch_bounds__(128) gprod_fwdc_{sig}(',
          f"    {args_c}, {_ptr_args('y', range(lo + 1), const=False)},",
          "    const float* __restrict__ ro_w, double* __restrict__ energy) {"] + head_c
    FC.append("  float " + ", ".join(f"o{cc} = 0.0f" for cc in range(seg_out)) + ";")
    FC += ["  if (c < n_ang) {"] + cload_lines("wl0")
    for i in used:
        _ssa(FC, i, prog.nodes[i])
    wloads(FC, feats)
    for b, f in enumerate(feats):
        FC += [f"    o{cc} = fmaf(w{b}, {_expr(u)}, o{cc});" for cc, u in sorted((f or {}).items()) if u is not None]
    FC += ["  } else if (c < kept) {", "    const float x0 = __ldg(m0 + (int64_t)a * wl0 + c) * s;"]
    for i in used_s:
        _ssa(FC, i, ops_s[i])
    wloads(FC, feats_s)
    for b, f in enumerate(feats_s):
        FC += [f"    o{cc} = fmaf(w{b}, {_expr(u)}, o{cc});" for cc, u in sorted(f.items())]
    FC.append("  }")
    FC.append("  if (active) {")
    for l in range(lo + 1):
        for m in range(2 * l + 1):
            FC.append(f"  y{l}[((int64_t)a * {2 * l + 1} + {m}) * C + oc] = o{l * l + m};")
    FC.append("  }")
    FC += ["  if (ro_w) {",
           "    double e = active ? (double)o0 * (double)__ldg(ro_w + oc) : 0.0;",
           "    #pragma unroll",
           "    for (int off = 16; off > 0; off >>= 1) e += loup_shfl_xor32(e, off);",
           "    __shared__ double s_e[4];",
           "    if ((threadIdx.x & 31) == 0) s_e[threadIdx.x >> 5] = e;",
           "    __syncthreads();",
           "    if (threadIdx.x == 0) {",
           "      double t = 0.0;",
           "      for (int i = 0; i < (int)(blockDim.x >> 5); ++i) t += s_e[i];",
           "      atomicAdd(energy, t);",
           "    }",
           "  }",
           "}"]
    BC = [f'extern "C" __global__ void __launch_bounds__(128) gprod_bwdc_{sig}(',
          f"    {args_c}, {_ptr_args('gin', range(lo + 1))},",
          f"    {_ptr_args('dm', range(4), const=False)}, float* __restrict__ dD, const float* __restrict__ gseed) {{"] + \
        head_c
    for l in range(lo + 1):
        for m in range(2 * l + 1):
            seed = " + (gseed ? __ldg(gseed + oc) : 0.0f)" if l == 0 else ""
            BC.append(f"  const float g{l * l + m} = active ? (__ldg(gin{l} + ((int64_t)a * {2 * l + 1} + {m}) * C + oc){seed}) : 0.0f;")
    BC += ["  float dot = 0.0f;", "  if (c < n_ang) {"] + cload_lines("wl0")
    for i in used:
        _ssa(BC, i, prog.nodes[i])
    wloads(BC, feats)
    adj_b = adjoint(BC, full_ops, used, feats)
    for l in range(4):
        for m in range(2 * l + 1):
            i = l * l + m
            dx = adj_b.get(-1 - i, "0.0f")
            BC.append(f"    dot = fmaf({dx}, x{i}, dot);")
            BC.append(f"    dm0[(int64_t)a * wl0 + c] = {dx} * s;" if l == 0 else
                      f"    if (p{l} >= 0) dm{l}[((int64_t)a * {2 * l + 1} + {m}) * wl{l} + p{l}] = {dx} * s;")
    BC += ["  } else if (c < kept) {", "    const float x0 = __ldg(m0 + (int64_t)a * wl0 + c) * s;"]
    for i in used_s:
        _ssa(BC, i, ops_s[i])
    wloads(BC, feats_s)
    dx0_b = adjoint(BC, ops_s, used_s, feats_s).get(-1, "0.0f")
    BC += [f"    dm0[(int64_t)a * wl0 + c] = {dx0_b} * s;", f"    dot = {dx0_b} * x0;",
           "  } else if (c < wl0) {", "    dm0[(int64_t)a * wl0 + c] = 0.0f;", "  }"]
    BC += ["  if (dD) {",
           "    #pragma unroll",
           "    for (int off = 16; off > 0; off >>= 1) dot += loup_shfl_xor32(dot, off);",
           "    if ((threadIdx.x & 31) == 0) atomicAdd(dD + a, -s * dot);",
           "  }",
           "}"]
    compact_src = "\n".join(FC) + "\n\n" + "\n".join(BC) + "\n"
    if lo == 0:
        # Fused product fwd + linear/bias/silu/linear readout fwd&bwd (ro_H = 16) + product bwd, one block per atom
        # (blockDim = C rounded up to 32, C in 16..512, multiple of 16; generic.cu uses it only for C <= 512).
        RF = [
            "template <int MAX_B, int MIN_BLK>",
            f"__global__ void __launch_bounds__(MAX_B, MIN_BLK) gprod_ro1_fused_{sig}(",
            f"    {args_in}, const float* __restrict__ sc_skip16, const float* __restrict__ ro_W1,",
            "    const float* __restrict__ ro_b1, const float* __restrict__ ro_W2, float ro_act_c,",
            "    float* __restrict__ d_hidden16, double* __restrict__ out_energy,",
            f"    {_ptr_args('dm', range(4), const=False)}, float* __restrict__ dD) {{",
            "  const int a = blockIdx.x, c = threadIdx.x;",
            "  if (a >= N) return;",
            "  const bool active = c < C;",
            "  const float s = D ? 1.0f / (D[a] + 1.0f) : 1.0f;",
            "  const float* wr = w + (int64_t)sp[a] * w_stride + c;",
        ] + loads_g
        for i in used:
            _ssa(RF, i, prog.nodes[i])
        RF.append("  float y0 = 0.0f;")
        for b, f in enumerate(feats):
            items = [(cc, u) for cc, u in sorted((f or {}).items()) if u is not None]
            if items:
                RF.append(f"  const float w{b} = active ? __ldg(wr + {b} * C) : 0.0f;")
                for cc, u in items:
                    assert cc == 0
                    RF.append(f"  y0 = fmaf(w{b}, {_expr(u)}, y0);")
        ro_block = [
            "  __shared__ float s_y[512];",
            "  __shared__ float s_part[32][16];",
            "  __shared__ float s_dh[16];",
            "  if (active) s_y[c] = y0;",
            "  __syncthreads();",
            "  if (active) {",
            "    const int k = c & 15, c0 = (c >> 4) * 16;",
            "    float p = 0.0f;",
            "    #pragma unroll",
            "    for (int q = 0; q < 16; ++q) p = fmaf(s_y[c0 + q], __ldg(ro_W1 + (c0 + q) * 16 + k), p);",
            "    s_part[c >> 4][k] = p;",
            "  }",
            "  __syncthreads();",
            "  if (c < 16) {",
            "    float hsum = (sc_skip16 ? __ldg(sc_skip16 + (int64_t)a * 16 + c) : 0.0f) + __ldg(ro_b1 + c);",
            "    const int n_chunks = C >> 4;",
            "    for (int j = 0; j < n_chunks; ++j) hsum += s_part[j][c];",
            "    const float sig = 1.0f / (1.0f + expf(-hsum));",
            "    const float w2 = __ldg(ro_W2 + c) * ro_act_c;",
            "    double e = (double)(hsum * sig) * (double)w2;",
            "    const float dh = sig * (1.0f + hsum * (1.0f - sig)) * w2;",
            "    s_dh[c] = dh;",
            "    d_hidden16[(int64_t)a * 16 + c] = dh;",
            "    #pragma unroll",
            "    for (int off = 8; off > 0; off >>= 1) e += loup_shfl_xor16_low(e, off);",
            "    if (c == 0) atomicAdd(out_energy, e);",
            "  }",
            "  __syncthreads();",
            "  float g0 = 0.0f;",
            "  if (active) {",
            "    #pragma unroll",
            "    for (int k = 0; k < 16; ++k) g0 = fmaf(s_dh[k], __ldg(ro_W1 + c * 16 + k), g0);",
            "  }",
        ]
        ro_block_c = [
            "  __shared__ float s_y[512];",
            "  __shared__ float s_part[32][16];",
            "  __shared__ float s_dh[16];",
            "  s_y[c] = y0;",
            "  __syncthreads();",
            "  {",
            "    const int k = c & 15, c0 = (c >> 4) * 16;",
            "    float p = 0.0f;",
            "    #pragma unroll",
            "    for (int q = 0; q < 16; ++q) p = fmaf(s_y[c0 + q], __ldg(ro_W1 + (c0 + q) * 16 + k), p);",
            "    s_part[c >> 4][k] = p;",
            "  }",
            "  __syncthreads();",
            "  if (c < 16) {",
            "    float hsum = (sc_skip16 ? __ldg(sc_skip16 + (int64_t)a * 16 + c) : 0.0f) + __ldg(ro_b1 + c);",
            "    const int n_chunks = (int)(blockDim.x >> 4);",
            "    for (int j = 0; j < n_chunks; ++j) hsum += s_part[j][c];",
            "    const float sig = 1.0f / (1.0f + expf(-hsum));",
            "    const float w2 = __ldg(ro_W2 + c) * ro_act_c;",
            "    double e = (double)(hsum * sig) * (double)w2;",
            "    const float dh = sig * (1.0f + hsum * (1.0f - sig)) * w2;",
            "    s_dh[c] = dh;",
            "    d_hidden16[(int64_t)a * 16 + c] = dh;",
            "    #pragma unroll",
            "    for (int off = 8; off > 0; off >>= 1) e += loup_shfl_xor16_low(e, off);",
            "    if (c == 0) atomicAdd(out_energy, e);",
            "  }",
            "  __syncthreads();",
            "  float g0 = 0.0f;",
            "  #pragma unroll",
            "  for (int k = 0; k < 16; ++k) g0 = fmaf(s_dh[k], __ldg(ro_W1 + c * 16 + k), g0);",
        ]
        RF += ro_block
        # Backward SSA reusing x0..x15, v_i, and w{b} already in registers
        adj_rf = {}
        def add_rf(u, ab):
            name = f"d{_expr(u)}"
            a_, b_ = ab
            if u in adj_rf:
                RF.append(f"  {name} = fmaf({a_}, {b_}, {name});")
            else:
                RF.append(f"  float {name} = {a_} * {b_};")
            adj_rf[u] = name
        for b, f in enumerate(feats):
            items = [(cc, u) for cc, u in sorted((f or {}).items()) if u is not None]
            for cc, u in items:
                add_rf(u, (f"w{b}", f"g{cc}"))
        for i in reversed(used):
            if i not in adj_rf:
                continue
            op, da = prog.nodes[i], adj_rf[i]
            if op[0] == "mul":
                add_rf(op[1], (da, _expr(op[2])))
                add_rf(op[2], (da, _expr(op[1])))
            elif op[0] == "lin":
                for cc, u in op[1]:
                    add_rf(u, (_literal(cc), da))
            else:
                for a_, b_ in op[1]:
                    add_rf(a_, (da, _expr(b_)))
                    add_rf(b_, (da, _expr(a_)))
        RF.append("  float dot = 0.0f;")
        rf_stores = []
        for l in range(4):
            for m in range(2 * l + 1):
                i = l * l + m
                dx = adj_rf.get(-1 - i, "0.0f")
                RF.append(f"  dot = fmaf({dx}, x{i}, dot);")
                rf_stores.append((len(RF), l, f"((int64_t)a * {2 * l + 1} + {m}) * C + c", f"{dx} * s"))
                RF.append(f"  if (active) dm{l}[((int64_t)a * {2 * l + 1} + {m}) * C + c] = {dx} * s;")
        RF += [
            "  if (dD) {",
            "    #pragma unroll",
            "    for (int off = 16; off > 0; off >>= 1) dot += loup_shfl_xor32(dot, off);",
            "    __shared__ float red[16];",
            "    if ((c & 31) == 0) red[c >> 5] = dot;",
            "    __syncthreads();",
            "    if (c == 0) {",
            "      float total = 0.0f;",
            "      const int nw = (int)(blockDim.x >> 5);",
            "      for (int w_i = 0; w_i < nw; ++w_i) total += red[w_i];",
            "      atomicAdd(dD + a, -s * total);",
            "    }",
            "  }",
            "}",
        ]
        # S127: the same fused kernel for a layer whose message has only its scalar part (S125's pruned layers:
        # lin_1..3 exactly zero): the program with x1..x15 = 0 propagated (dead mul / lin / dot terms and feature
        # terms dropped; the kept sums keep their order, so y0 and dm0 are the full kernel's values up to the sign of
        # zero), m0 the only input and dm0 the only gradient written (the pruned layer reads no other).
        RS = [
            "template <int MAX_B, int MIN_BLK>",
            f"__global__ void __launch_bounds__(MAX_B, MIN_BLK) gprod_ro1s_fused_{sig}(",
            f"    {args_in}, const float* __restrict__ sc_skip16, const float* __restrict__ ro_W1,",
            "    const float* __restrict__ ro_b1, const float* __restrict__ ro_W2, float ro_act_c,",
            "    float* __restrict__ d_hidden16, double* __restrict__ out_energy,",
            f"    {_ptr_args('dm', range(4), const=False)}, float* __restrict__ dD) {{",
            "  const int a = blockIdx.x, c = threadIdx.x;",
            "  if (a >= N) return;",
            "  const bool active = c < C;",
            "  const float s = D ? 1.0f / (D[a] + 1.0f) : 1.0f;",
            "  const float* wr = w + (int64_t)sp[a] * w_stride + c;",
            "  const float x0 = active ? __ldg(m0 + (int64_t)a * C + c) * s : 0.0f;",
        ]
        for i in used_s:
            _ssa(RS, i, ops_s[i])
        RS.append("  float y0 = 0.0f;")
        for b, f in enumerate(feats_s):
            if f:
                RS.append(f"  const float w{b} = active ? __ldg(wr + {b} * C) : 0.0f;")
                RS += [f"  y0 = fmaf(w{b}, {_expr(u)}, y0);" for _, u in sorted(f.items())]
        RS += ro_block
        adj_s = {}
        def add_s(u, ab):
            name = f"d{_expr(u)}"
            if u in adj_s:
                RS.append(f"  {name} = fmaf({ab[0]}, {ab[1]}, {name});")
            else:
                RS.append(f"  float {name} = {ab[0]} * {ab[1]};")
            adj_s[u] = name
        for b, f in enumerate(feats_s):
            for cc, u in sorted(f.items()):
                add_s(u, (f"w{b}", f"g{cc}"))
        for i in reversed(used_s):
            if i not in adj_s:
                continue
            op, da = ops_s[i], adj_s[i]
            if op[0] == "mul":
                add_s(op[1], (da, _expr(op[2])))
                add_s(op[2], (da, _expr(op[1])))
            elif op[0] == "lin":
                for cc, u in op[1]:
                    add_s(u, (_literal(cc), da))
            else:
                for a_, b_ in op[1]:
                    add_s(a_, (da, _expr(b_)))
                    add_s(b_, (da, _expr(a_)))
        dx0 = adj_s.get(-1, "0.0f")
        RS += [
            f"  if (active) dm0[(int64_t)a * C + c] = {dx0} * s;",
            "  if (dD) {",
            f"    float dot = {dx0} * x0;",
            "    #pragma unroll",
            "    for (int off = 16; off > 0; off >>= 1) dot += loup_shfl_xor32(dot, off);",
            "    __shared__ float red[16];",
            "    if ((c & 31) == 0) red[c >> 5] = dot;",
            "    __syncthreads();",
            "    if (c == 0) {",
            "      float total = 0.0f;",
            "      const int nw = (int)(blockDim.x >> 5);",
            "      for (int w_i = 0; w_i < nw; ++w_i) total += red[w_i];",
            "      atomicAdd(dD + a, -s * total);",
            "    }",
            "  }",
            "}",
        ]
        # S130: the same fused kernel on compact channels (GenericLayer::lin_compact, certified at load from exact
        # zeros): C = the kept channels (angular first, a multiple of 4 with zero-weight padding), blockDim = C rounded
        # up to 32. Threads c < n_ang run the full program with x_lm read at c < w_l of degree l's compact buffer (zero
        # beyond: an exactly zero projection column), the others the S127 scalar program (their x1..x15 are exactly
        # zero). Each branch recomputes its forward values after the readout barrier; dm_l is written at the angular
        # thread's columns (the pad columns stay zero from allocation).
        cloads = cload_lines("C")
        RC = [
            "template <int MAX_B, int MIN_BLK>",
            f"__global__ void __launch_bounds__(MAX_B, MIN_BLK) gprod_ro1c_fused_{sig}(",
            "    int N, int C, int n_ang, int wl1, int wl2, int wl3, const int* __restrict__ pos, " +
            _ptr_args("m", range(4)) + ",",
            "    const float* __restrict__ D, const float* __restrict__ w, int64_t w_stride, const int* __restrict__ sp,",
            "    const float* __restrict__ sc_skip16, const float* __restrict__ ro_W1, const float* __restrict__ ro_b1,",
            "    const float* __restrict__ ro_W2, float ro_act_c, float* __restrict__ d_hidden16,",
            f"    double* __restrict__ out_energy, {_ptr_args('dm', range(4), const=False)}, float* __restrict__ dD) {{",
            "  const int a = blockIdx.x, c = threadIdx.x;",
            "  if (a >= N) return;",
            "  const float s = D ? 1.0f / (D[a] + 1.0f) : 1.0f;",
            "  const float* wr = w + (int64_t)sp[a] * w_stride + c;",
            "  float y0 = 0.0f;",
            "  if (c < n_ang) {",
        ] + cloads
        for i in used:
            _ssa(RC, i, prog.nodes[i])
        wloads(RC, feats)
        for b, f in enumerate(feats):
            RC += [f"    y0 = fmaf(w{b}, {_expr(u)}, y0);" for _, u in sorted((f or {}).items()) if u is not None]
        RC += ["  } else if (c < C) {", "    const float x0 = __ldg(m0 + (int64_t)a * C + c) * s;"]
        for i in used_s:
            _ssa(RC, i, ops_s[i])
        wloads(RC, feats_s)
        for b, f in enumerate(feats_s):
            RC += [f"    y0 = fmaf(w{b}, {_expr(u)}, y0);" for _, u in sorted(f.items())]
        RC.append("  }")
        RC += ro_block_c
        RC += ["  float dot = 0.0f;", "  if (c < n_ang) {"] + cloads
        for i in used:
            _ssa(RC, i, prog.nodes[i])
        wloads(RC, feats)
        adj_c = adjoint(RC, full_ops, used, feats)
        for l in range(4):
            for m in range(2 * l + 1):
                i = l * l + m
                dx = adj_c.get(-1 - i, "0.0f")
                RC.append(f"    dot = fmaf({dx}, x{i}, dot);")
                RC.append(f"    dm0[(int64_t)a * C + c] = {dx} * s;" if l == 0 else
                          f"    if (p{l} >= 0) dm{l}[((int64_t)a * {2 * l + 1} + {m}) * wl{l} + p{l}] = {dx} * s;")
        RC += ["  } else if (c < C) {", "    const float x0 = __ldg(m0 + (int64_t)a * C + c) * s;"]
        for i in used_s:
            _ssa(RC, i, ops_s[i])
        wloads(RC, feats_s)
        dx0_c = adjoint(RC, ops_s, used_s, feats_s).get(-1, "0.0f")
        RC += [f"    dm0[(int64_t)a * C + c] = {dx0_c} * s;", f"    dot = {dx0_c} * x0;"]
        RC += [
            "  }",
            "  if (dD) {",
            "    #pragma unroll",
            "    for (int off = 16; off > 0; off >>= 1) dot += loup_shfl_xor32(dot, off);",
            "    __shared__ float red[16];",
            "    if ((c & 31) == 0) red[c >> 5] = dot;",
            "    __syncthreads();",
            "    if (c == 0) {",
            "      float total = 0.0f;",
            "      const int nw = (int)(blockDim.x >> 5);",
            "      for (int w_i = 0; w_i < nw; ++w_i) total += red[w_i];",
            "      atomicAdd(dD + a, -s * total);",
            "    }",
            "  }",
            "}",
        ]
        src = ("\n".join(F) + "\n\n" + "\n".join(B) + "\n\n" + "\n".join(RF) + "\n\n" + "\n".join(RS) + "\n\n" +
               "\n".join(RC) + "\n\n" + compact_src)
        if dm_half:
            src += ("\n" + "\n".join(_half_variant(B, b_stores, f"gprod_bwd_{sig}", f"gprod_bwd_h2_{sig}")) + "\n\n" +
                    "\n".join(_half_variant(RF, rf_stores, f"gprod_ro1_fused_{sig}", f"gprod_ro1_fused_h2_{sig}")) +
                    "\n")
        if lab_variants and sig in LAB_PRODUCT_SIGS:
            src += "\n" + _emit_ro1_lab_variants(sig, prog, feats, used, args_in, loads_g, ro_block, dm_half=dm_half)
        return src, lo
    src = "\n".join(F) + "\n\n" + "\n".join(B) + "\n\n" + compact_src
    if dm_half:
        src += "\n" + "\n".join(_half_variant(B, b_stores, f"gprod_bwd_{sig}", f"gprod_bwd_h2_{sig}")) + "\n"
    if lab_variants and sig in LAB_SO3_SIGS:
        if sig == "dd662f9d3a2b5b2b":
            src += "\n" + _emit_so3_dd66_lab_variants(sig, prog, feats, args_in, dm_half=dm_half)
        elif sig == "00dc9085957f7969":
            src += "\n" + _emit_so3_00dc_lab_variants(sig, prog, feats, args_in, dm_half=dm_half)
    return src, lo


def _scalar_prune(prog, feats):
    """S127: prog's nodes with the inputs x1..x15 exactly zero: ops (node -> op without its zero terms) for the nodes
    that stay nonzero, the nodes the remaining feature terms need (ascending, SSA order) and the feature terms."""
    zero = set()
    ops = {}

    def z(u):
        return u in zero if u >= 0 else -1 - u >= 1

    for i, op in enumerate(prog.nodes):
        if op[0] == "mul":
            if z(op[1]) or z(op[2]):
                zero.add(i)
            else:
                ops[i] = op
        elif op[0] == "lin":
            t = tuple((c, u) for c, u in op[1] if not z(u))
            if t:
                ops[i] = ("lin", t)
            else:
                zero.add(i)
        else:
            t = tuple((a_, b_) for a_, b_ in op[1] if not (z(a_) or z(b_)))
            if t:
                ops[i] = ("dot", t)
            else:
                zero.add(i)
    feats_s = [{cc: u for cc, u in (f or {}).items() if u is not None and not z(u)} for f in feats]
    need, stack = set(), [u for f in feats_s for u in f.values() if u >= 0]
    while stack:
        i = stack.pop()
        if i in need:
            continue
        need.add(i)
        op = ops[i]
        refs = [op[1], op[2]] if op[0] == "mul" else [u for _, u in op[1]] if op[0] == "lin" else \
            [x for ab in op[1] for x in ab]
        stack += [u for u in refs if u >= 0]
    return ops, sorted(need), feats_s


def _f32_val(v: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(v)))[0]


def _poly_mul(a: dict, b: dict) -> dict:
    out: dict = defaultdict(float)
    for ma, ca in a.items():
        for mb, cb in b.items():
            out[tuple(sorted(ma + mb))] += ca * cb
    return {m: c for m, c in out.items() if abs(c) > 1e-12}


def _poly_add_scaled(acc: dict, poly: dict, scale: float) -> None:
    for m, c in poly.items():
        acc[m] += scale * c


def _expand_feats(prog, feats):
    """Expand each feature root in prog into exact monomial dicts {(i, ...): coeff} using float32 literals."""
    vals = []

    def get(u):
        return {(-1 - u,): 1.0} if u < 0 else vals[u]

    for op in prog.nodes:
        if op[0] == "mul":
            vals.append(_poly_mul(get(op[1]), get(op[2])))
        elif op[0] == "lin":
            acc: dict = defaultdict(float)
            for c, u in op[1]:
                _poly_add_scaled(acc, get(u), _f32_val(c))
            vals.append({m: v for m, v in acc.items() if abs(v) > 1e-12})
        else:
            acc = defaultdict(float)
            for a_, b_ in op[1]:
                _poly_add_scaled(acc, _poly_mul(get(a_), get(b_)), 1.0)
            vals.append({m: v for m, v in acc.items() if abs(v) > 1e-12})
    out = []
    for f in feats:
        items = [(cc, u) for cc, u in sorted((f or {}).items()) if u is not None]
        assert len(items) == 1 and items[0][0] == 0, items
        out.append(get(items[0][1]))
    return out


def _emit_ro1_lab_variants(sig, prog, feats, used, args_in, loads_g, ro_block, dm_half=False):
    """Plan 1C lab fused readout variants for verified lmax_out=0 signatures (ae0a447b65f4fcd4):
    - Build B (gprod_ro1_unit_<sig>): stock forward + unit-seed gradient and Euler dot t_u before SiLU barriers.
    - Build C (gprod_ro1_euler_<sig>): gradient-first Euler product reconstructing P = (t_u + 2 P1 + P2) / 3 from
      the unit-seed gradient g = grad_z P using a deterministic per-invariant pair-product / k*x cover (zero solver
      dependency). After the readout forms gamma = g0, dm_l = (g0 * s) * g_i and dD receives -s * sum_c g0 * t_u.
    """
    from loupmd.export._fastmace import sc_factored

    _expr, _literal = sc_factored._expr, sc_factored._literal

    # Shared post-readout scaling + density reduction tail (exact gamma_c * t_u scaling fixes S142 item 33's dD bug)
    post_tail = [
        "  const float gs = g0 * s;",
    ]
    for l in range(4):
        for m in range(2 * l + 1):
            i = l * l + m
            post_tail.append(f"  if (active) dm{l}[((int64_t)a * {2 * l + 1} + {m}) * C + c] = dx{i} * gs;")
    post_tail += [
        "  if (dD) {",
        "    float dot = g0 * t_u;",
        "    #pragma unroll",
        "    for (int off = 16; off > 0; off >>= 1) dot += loup_shfl_xor32(dot, off);",
        "    __shared__ float red[16];",
        "    if ((c & 31) == 0) red[c >> 5] = dot;",
        "    __syncthreads();",
        "    if (c == 0) {",
        "      float total = 0.0f;",
        "      const int nw = (int)(blockDim.x >> 5);",
        "      for (int w_i = 0; w_i < nw; ++w_i) total += red[w_i];",
        "      atomicAdd(dD + a, -s * total);",
        "    }",
        "  }",
        "}",
    ]

    post_tail_h2 = [
        "  const float gs = g0 * s;",
    ]
    for l in range(4):
        for m in range(2 * l + 1):
            i = l * l + m
            idx = f"((int64_t)a * {2 * l + 1} + {m}) * C + c"
            post_tail_h2.append(
                f"  if (active) loup_store_h2(dm{l}, {idx}, (int64_t)N * {2 * l + 1} * C, dx{i} * gs);"
            )
    post_tail_h2 += post_tail[17:]

    # ---------- Build B: gprod_ro1_unit_<sig> ----------
    RU = [
        "template <int MAX_B, int MIN_BLK>",
        "#if defined(LOUP_HIP)",
        f"__global__ void __launch_bounds__(MAX_B) gprod_ro1_unit_{sig}(",
        "#else",
        f"__global__ void __launch_bounds__(MAX_B, MIN_BLK) gprod_ro1_unit_{sig}(",
        "#endif",
        f"    {args_in}, const float* __restrict__ sc_skip16, const float* __restrict__ ro_W1,",
        "    const float* __restrict__ ro_b1, const float* __restrict__ ro_W2, float ro_act_c,",
        "    float* __restrict__ d_hidden16, double* __restrict__ out_energy,",
        f"    {_ptr_args('dm', range(4), const=False)}, float* __restrict__ dD) {{",
        "  const int a = blockIdx.x, c = threadIdx.x;",
        "  if (a >= N) return;",
        "  const bool active = c < C;",
        "  const float s = D ? 1.0f / (D[a] + 1.0f) : 1.0f;",
        "  const float* wr = w + (int64_t)sp[a] * w_stride + c;",
    ] + loads_g
    for i in used:
        _ssa(RU, i, prog.nodes[i])
    RU.append("  float y0 = 0.0f;")
    for b, f in enumerate(feats):
        items = [(cc, u) for cc, u in sorted((f or {}).items()) if u is not None]
        if items:
            RU.append(f"  const float w{b} = active ? __ldg(wr + {b} * C) : 0.0f;")
            for cc, u in items:
                assert cc == 0
                RU.append(f"  y0 = fmaf(w{b}, {_expr(u)}, y0);")
    # Unit-seed backward SSA before readout barriers (seed g0 = 1.0f -> feature seed is w{b})
    adj_u = {}

    def add_u(u, ab):
        name = f"d{_expr(u)}"
        a_, b_ = ab
        if u in adj_u:
            RU.append(f"  {name} = fmaf({a_}, {b_}, {name});")
        else:
            if b_ is None:
                RU.append(f"  float {name} = {a_};")
            else:
                RU.append(f"  float {name} = {a_} * {b_};")
        adj_u[u] = name

    for b, f in enumerate(feats):
        for cc, u in sorted((f or {}).items()):
            if u is not None:
                assert cc == 0
                add_u(u, (f"w{b}", None))
    for i in reversed(used):
        if i not in adj_u:
            continue
        op, da = prog.nodes[i], adj_u[i]
        if op[0] == "mul":
            add_u(op[1], (da, _expr(op[2])))
            add_u(op[2], (da, _expr(op[1])))
        elif op[0] == "lin":
            for cc, u in op[1]:
                add_u(u, (_literal(cc), da))
        else:
            for a_, b_ in op[1]:
                add_u(a_, (da, _expr(b_)))
                add_u(b_, (da, _expr(a_)))
    for i in range(16):
        if -1 - i not in adj_u:
            RU.append(f"  const float dx{i} = 0.0f;")
    RU.append("  float t_u = dx0 * x0;")
    for i in range(1, 16):
        RU.append(f"  t_u = fmaf(dx{i}, x{i}, t_u);")
    RU += ro_block + post_tail

    # ---------- Build C: gprod_ro1_euler_<sig> ----------
    polys = _expand_feats(prog, feats)
    assert len(polys) == 13, len(polys)
    # Verify scalar and norm features (indices 0..8) and extract exact float32 norm constants C1, C2, C3
    assert polys[0] == {(0,): 1.0} and polys[1] == {(0, 0): 1.0} and polys[2] == {(0, 0, 0): 1.0}
    c1 = polys[3][(1, 1)]
    c2 = polys[5][(4, 4)]
    c3 = polys[7][(9, 9)]
    for i in range(1, 4):
        assert abs(polys[3][(i, i)] - c1) < 1e-12 and abs(polys[4][(0, i, i)] - c1) < 1e-12
    for i in range(4, 9):
        assert abs(polys[5][(i, i)] - c2) < 1e-12 and abs(polys[6][(0, i, i)] - c2) < 1e-12
    for i in range(9, 16):
        assert abs(polys[7][(i, i)] - c3) < 1e-12 and abs(polys[8][(0, i, i)] - c3) < 1e-12
    assert len(polys[3]) == 3 and len(polys[4]) == 3
    assert len(polys[5]) == 5 and len(polys[6]) == 5
    assert len(polys[7]) == 7 and len(polys[8]) == 7

    # Extract exact angular cubic gradient terms for features 9..12, scaled by 1 / c2 (applied once per invariant)
    coeff_vals = {}
    records = []
    for inv in (9, 10, 11, 12):
        poly = polys[inv]
        grad = defaultdict(lambda: defaultdict(float))
        for mon, coeff in sorted(poly.items()):
            assert len(mon) == 3 and 0 not in mon, mon
            cnts: dict = defaultdict(int)
            for v in mon:
                cnts[v] += 1
            for v, cnt in cnts.items():
                rem = list(mon)
                rem.remove(v)
                grad[v][(rem[0], rem[1])] += coeff * cnt
        for v in sorted(grad):
            for (j, k), c in sorted(grad[v].items()):
                if abs(c) > 1e-12:
                    c_sc = c / c2
                    key = (inv, round(abs(c_sc), 5))
                    if key not in coeff_vals:
                        coeff_vals[key] = abs(c_sc)
                    else:
                        assert abs(coeff_vals[key] - abs(c_sc)) < 1e-6
                    records.append((len(records), inv, v, 1 if c_sc > 0 else -1, key, j, k))

    # Deterministic per-invariant greedy set cover over {P(j, k) = x_j * x_k, K(cid, j), K(cid, k)}
    uncovered = [r for r in records if r[5] != r[6]]
    cand_to_terms = defaultdict(set)
    for tid, inv, v, sgn, cid, j, k in uncovered:
        cand_to_terms[("P", inv, j, k)].add(tid)
        cand_to_terms[("K", cid, j)].add(tid)
        cand_to_terms[("K", cid, k)].add(tid)
    rem_ids = {r[0] for r in uncovered}
    chosen_set = set()
    while rem_ids:
        best = max(
            cand_to_terms.keys(),
            key=lambda c: (len(cand_to_terms[c] & rem_ids), 1 if c[0] == "P" else 0, -len(str(c)), str(c)),
        )
        chosen_set.add(best)
        rem_ids -= cand_to_terms[best]
    assign = {}
    for tid, inv, v, sgn, cid, j, k in uncovered:
        opts = [("P", inv, j, k), ("K", cid, j), ("K", cid, k)]
        valid = [o for o in opts if o in chosen_set]
        assign[tid] = max(valid, key=lambda o: (len(cand_to_terms[o]), 1 if o[0] == "P" else 0, str(o)))

    # Use 1-arg __launch_bounds__(MAX_B) on HIP to avoid CDNA VGPR spills; 2-arg on CUDA for 64-reg 2x occupancy.
    RE = [
        "template <int MAX_B, int MIN_BLK>",
        "#if defined(LOUP_HIP)",
        f"__global__ void __launch_bounds__(MAX_B) gprod_ro1_euler_{sig}(",
        "#else",
        f"__global__ void __launch_bounds__(MAX_B, MIN_BLK) gprod_ro1_euler_{sig}(",
        "#endif",
        f"    {args_in}, const float* __restrict__ sc_skip16, const float* __restrict__ ro_W1,",
        "    const float* __restrict__ ro_b1, const float* __restrict__ ro_W2, float ro_act_c,",
        "    float* __restrict__ d_hidden16, double* __restrict__ out_energy,",
        f"    {_ptr_args('dm', range(4), const=False)}, float* __restrict__ dD) {{",
        "  const int a = blockIdx.x, c = threadIdx.x;",
        "  if (a >= N) return;",
        "  const bool active = c < C;",
        "  const float s = D ? 1.0f / (D[a] + 1.0f) : 1.0f;",
        "  const float* wr = w + (int64_t)sp[a] * w_stride + c;",
    ] + loads_g + [
        "  const float x0_2 = x0 * x0;",
    ]
    for i in range(1, 16):
        RE.append(f"  const float sq{i} = x{i} * x{i};")
    RE += [
        "  const float q1 = sq1 + sq2 + sq3;",
        "  const float q2 = sq4 + sq5 + sq6 + sq7 + sq8;",
        "  const float q3 = sq9 + sq10 + sq11 + sq12 + sq13 + sq14 + sq15;",
        f"  const float N1 = {_f32_hex(c1)} * q1;",
        f"  const float N2 = {_f32_hex(c2)} * q2;",
        f"  const float N3 = {_f32_hex(c3)} * q3;",
    ]
    for b in range(9):
        RE.append(f"  const float w{b} = active ? __ldg(wr + {b} * C) : 0.0f;")
    RE += [
        "  const float P1 = w0 * x0;",
        "  const float P2 = fmaf(w7, N3, fmaf(w5, N2, fmaf(w3, N1, w1 * x0_2)));",
        "  float dx0 = fmaf(w8, N3, fmaf(w6, N2, fmaf(w4, N1, fmaf(3.0f * w2, x0_2, fmaf(2.0f * w1, x0, w0)))));",
        f"  const float s1 = {_f32_hex(2.0 * c1)} * fmaf(w4, x0, w3);",
        f"  const float s2 = {_f32_hex(2.0 * c2)} * fmaf(w6, x0, w5);",
        f"  const float s3 = {_f32_hex(2.0 * c3)} * fmaf(w8, x0, w7);",
    ]
    for i in range(1, 4):
        RE.append(f"  float dx{i} = s1 * x{i};")
    for i in range(4, 9):
        RE.append(f"  float dx{i} = s2 * x{i};")
    for i in range(9, 16):
        RE.append(f"  float dx{i} = s3 * x{i};")

    for inv in (9, 10, 11, 12):
        inv_recs = [r for r in records if r[1] == inv]
        RE.append(f"  {{ const float a{inv} = (active ? __ldg(wr + {inv} * C) : 0.0f) * {_f32_hex(c2)};")
        cids = sorted({r[4] for r in inv_recs})
        cid_name = {}
        for ci, cid in enumerate(cids):
            nm = f"k{inv}_{ci}"
            cid_name[cid] = nm
            RE.append(f"    const float {nm} = a{inv} * {_f32_hex(coeff_vals[cid])};")
        p_emitted = {}
        for p in sorted({assign[r[0]] for r in inv_recs if r[0] in assign and assign[r[0]][0] == "P"}):
            _, _, j, k = p
            pname = f"p{inv}_{j}_{k}"
            p_emitted[p] = pname
            RE.append(f"    const float {pname} = x{j} * x{k};")
        k_emitted = {}
        for ko in sorted({assign[r[0]] for r in inv_recs if r[0] in assign and assign[r[0]][0] == "K"}):
            _, cid, xid = ko
            kname = f"kx{inv}_{cids.index(cid)}_{xid}"
            k_emitted[ko] = kname
            RE.append(f"    const float {kname} = {cid_name[cid]} * x{xid};")
        for tid, _, v, sgn, cid, j, k in inv_recs:
            sign_str = "" if sgn > 0 else "-"
            if j == k:
                RE.append(f"    dx{v} = fmaf({sign_str}{cid_name[cid]}, sq{j}, dx{v});")
            else:
                o = assign[tid]
                if o[0] == "P":
                    RE.append(f"    dx{v} = fmaf({sign_str}{cid_name[cid]}, {p_emitted[o]}, dx{v});")
                else:
                    _, _, xid = o
                    other = k if xid == j else j
                    RE.append(f"    dx{v} = fmaf({sign_str}{k_emitted[o]}, x{other}, dx{v});")
        RE.append("  }")
    RE.append("  float t_u = dx0 * x0;")
    for i in range(1, 16):
        RE.append(f"  t_u = fmaf(dx{i}, x{i}, t_u);")
    RE.append(f"  const float y0 = fmaf(2.0f, P1, t_u + P2) * {_f32_hex(1.0 / 3.0)};")
    RE_body = RE[6:]
    RE_full = RE + ro_block + post_tail
    out_text = "\n".join(RU) + "\n\n" + "\n".join(RE_full) + "\n"
    if dm_half:
        RE_h2 = [
            "template <int MAX_B, int MIN_BLK>",
            "#if defined(LOUP_HIP)",
            f"__global__ void __launch_bounds__(MAX_B) gprod_ro1_euler_h2_{sig}(",
            "#else",
            f"__global__ void __launch_bounds__(MAX_B, MIN_BLK) gprod_ro1_euler_h2_{sig}(",
            "#endif",
        ] + RE_body + ro_block + post_tail_h2
        out_text += "\n" + "\n".join(RE_h2) + "\n"
    return out_text


def _emit_so3_dd66_lab_variants(sig, prog, feats, args_in, dm_half=False):
    """SO(3) Clebsch-Gordan block-collapsed gprod_fwd / gprod_bwd / gprod_bwd_h2 for dd662f9d3a2b5b2b
    (29 features, lmax_in=3, lmax_out=1, nu=3). Exploits the exact algebraic identities across all 29 features:
      - Norms + x0/x1 scalars (15 features: 0..8, 13..18) collapsed into one scalar pass.
      - Single bilinear operator T(x3): R^5 -> R^3 unifies B23 = T(x3) x2 (feats 11, 26, 27, 28) and
        G13 = T(x3)^T g1 (feats 20, 24, 25).
      - Single linear map M(q): R^5 -> Sym_0(3) and adjoint M*(u, v) unify feats 19, 21, 22, 23, 28.
      - Quadratic l=2 irreps Q11(x1), Q22(x2), Q33(x3) computed once each in tight scopes, dropping live
        registers from 151-168 (3 blk/SM) to 72-80 (6-7 blk/SM, 0 spills) and cutting SASS by 23-30%.
    Verifies exact polynomial identity against prog/feats at codegen time (no silent drift).
    """
    assert sig == "dd662f9d3a2b5b2b" and len(feats) == 29

    # Expand prog nodes symbolically to verify all SO(3) block constants against this exact signature
    node_vals = []

    def _get(u):
        return {(-1 - u,): 1.0} if u < 0 else node_vals[u]

    for op in prog.nodes:
        if op[0] == "mul":
            node_vals.append(_poly_mul(_get(op[1]), _get(op[2])))
        elif op[0] == "lin":
            acc: dict = defaultdict(float)
            for c, u in op[1]:
                _poly_add_scaled(acc, _get(u), _f32_val(c))
            node_vals.append({m: v for m, v in acc.items() if abs(v) > 1e-12})
        else:
            acc = defaultdict(float)
            for a_, b_ in op[1]:
                _poly_add_scaled(acc, _poly_mul(_get(a_), _get(b_)), 1.0)
            node_vals.append({m: v for m, v in acc.items() if abs(v) > 1e-12})
    fpolys = [{cc: _get(u) for cc, u in sorted((f or {}).items()) if u is not None} for f in feats]

    C1 = fpolys[3][0][(1, 1)]
    C2 = fpolys[5][0][(4, 4)]
    C3 = fpolys[7][0][(9, 9)]
    # Exact CG constants of the real spherical harmonic basis (verified below against fpolys):
    MA = _f32_val(0.3162277638912201)     # 1 / sqrt(10)
    MB = _f32_val(0.547722578048706)      # sqrt(3 / 10)
    S2 = _f32_val(1.4142135381698608)     # sqrt(2)
    S2H = _f32_val(0.7071067690849304)    # sqrt(2) / 2
    C11_A = _f32_val(0.40824830532073975) # 1 / sqrt(6)
    C11_B = _f32_val(0.8164966106414795)  # 2 / sqrt(6)
    Q22_A = _f32_val(1.0690449476242065)  # 2 * sqrt(2 / 7)
    Q22_B = _f32_val(0.9258201122283936)  # sqrt(6 / 7)
    Q22_C = _f32_val(0.5345224738121033)  # sqrt(2 / 7)
    Q22_D = _f32_val(0.26726123690605164) # sqrt(2 / 7) / 2
    Q22_E = _f32_val(0.4629100561141968)  # sqrt(6 / 7) / 2
    Q33_A = _f32_val(0.48795002698898315) # sqrt(5 / 21)
    Q33_B = _f32_val(0.9759000539779663)  # 2 * sqrt(5 / 21)
    Q33_C = _f32_val(0.7559289336204529)  # 2 / sqrt(7)
    Q33_D = _f32_val(0.771516740322113)   # sqrt(25 / 42)
    Q33_E = _f32_val(0.5976142883300781)  # sqrt(5 / 14)
    Q33_F = _f32_val(0.30860671401023865) # sqrt(2 / 21)
    Q33_G = _f32_val(0.5455447435379028)  # 5 / sqrt(84)
    Q33_H = _f32_val(0.32732683420181274) # 3 / sqrt(84)
    Q33_I = _f32_val(0.4364357888698578)  # 4 / sqrt(84)
    Q33_J = _f32_val(0.37796446681022644) # 1 / sqrt(7)
    T_A = _f32_val(0.11952286213636398)   # sqrt(1 / 70)
    T_B = _f32_val(0.4629100561141968)    # sqrt(3 / 14)
    T_C = _f32_val(0.29277002811431885)   # sqrt(3 / 35)
    T_D = _f32_val(0.37796446681022644)   # sqrt(1 / 7)
    T_E = _f32_val(0.41403934359550476)   # sqrt(6 / 35)
    T_F = _f32_val(0.47809144854545593)   # sqrt(8 / 35)
    T_G = _f32_val(0.5070925354957581)    # sqrt(9 / 35)

    # Self-verify all key algebraic identities against fpolys (catches any convention mismatch at codegen time)
    def _pcheck(p1, p2, tol=1e-6):
        keys = set(p1) | set(p2)
        err = max((abs(p1.get(k, 0.0) - p2.get(k, 0.0)) for k in keys), default=0.0)
        assert err < tol, f"SO(3) dd662f9d polynomial verification failed: max_err={err}"

    _pcheck(fpolys[3][0], {(i, i): C1 for i in range(1, 4)})
    _pcheck(fpolys[5][0], {(i, i): C2 for i in range(4, 9)})
    _pcheck(fpolys[7][0], {(i, i): C3 for i in range(9, 16)})
    q11_p = [
        {(1, 3): S2},
        {(1, 2): S2},
        {(1, 1): -C11_A, (2, 2): C11_B, (3, 3): -C11_A},
        {(2, 3): S2},
        {(1, 1): -S2H, (3, 3): S2H},
    ]
    q22_p = [
        {(4, 6): -Q22_A, (5, 7): Q22_B},
        {(4, 7): Q22_B, (5, 6): Q22_C, (5, 8): -Q22_B},
        {(4, 4): -Q22_C, (5, 5): Q22_D, (6, 6): Q22_C, (7, 7): Q22_D, (8, 8): -Q22_C},
        {(4, 5): Q22_B, (6, 7): Q22_C, (7, 8): Q22_B},
        {(5, 5): -Q22_E, (6, 8): -Q22_A, (7, 7): Q22_E},
    ]
    q33_p = [
        {(9, 13): -Q33_A, (10, 12): -Q33_B, (11, 13): Q33_C, (11, 15): Q33_A},
        {(9, 14): Q33_D, (10, 13): Q33_E, (10, 15): -Q33_D, (11, 12): Q33_F, (11, 14): -Q33_E},
        {(9, 9): -Q33_G, (11, 11): Q33_H, (12, 12): Q33_I, (13, 13): Q33_H, (15, 15): -Q33_G},
        {(9, 10): Q33_D, (10, 11): Q33_E, (12, 13): Q33_F, (13, 14): Q33_E, (14, 15): Q33_D},
        {(9, 11): -Q33_A, (11, 11): -Q33_J, (12, 14): -Q33_B, (13, 13): Q33_J, (13, 15): -Q33_A},
    ]
    t_mat = [
        [{(13,): -T_A, (15,): -T_B}, {(12,): -T_C, (14,): -T_D}, {(11,): T_E}, {(10,): T_D}, {(9,): T_B, (11,): T_A}],
        [{(10,): T_D}, {(11,): T_F}, {(12,): T_G}, {(13,): T_F}, {(14,): T_D}],
        [{(9,): T_B, (11,): -T_A}, {(10,): T_D}, {(13,): T_E}, {(12,): -T_C, (14,): T_D}, {(13,): -T_A, (15,): T_B}],
    ]

    def _pdot(a_list, b_list, sc=1.0):
        acc: dict = defaultdict(float)
        for pa, pb in zip(a_list, b_list):
            _poly_add_scaled(acc, _poly_mul(pa, pb), sc)
        return {m: v for m, v in acc.items() if abs(v) > 1e-12}

    def _m_apply(q_list, v_list):
        m00 = _pdot([q_list[2], q_list[4]], [{(): -MA}, {(): -MB}])
        m01 = _pdot([q_list[1]], [{(): MB}])
        m02 = _pdot([q_list[0]], [{(): MB}])
        m11 = _pdot([q_list[2]], [{(): 2.0 * MA}])
        m12 = _pdot([q_list[3]], [{(): MB}])
        m22 = _pdot([q_list[2], q_list[4]], [{(): -MA}, {(): MB}])
        return [_pdot([m00, m01, m02], v_list), _pdot([m01, m11, m12], v_list), _pdot([m02, m12, m22], v_list)]

    x1_p = [{(i,): 1.0} for i in range(1, 4)]
    x2_p = [{(i,): 1.0} for i in range(4, 9)]
    b23_p = [_pdot(t_mat[o], x2_p) for o in range(3)]
    _pcheck(fpolys[9][0], _pdot(q11_p, x2_p, C2))
    _pcheck(fpolys[10][0], _pdot(q22_p, x2_p, C2))
    _pcheck(fpolys[11][0], _pdot(x1_p, b23_p, C1))
    _pcheck(fpolys[12][0], _pdot(q33_p, x2_p, C2))
    for o in range(3):
        _pcheck(fpolys[20][o + 1], _pdot(q11_p, t_mat[o]))
        _pcheck(fpolys[21][o + 1], _m_apply(q22_p, x1_p)[o])
        _pcheck(fpolys[22][o + 1], _m_apply(q33_p, x1_p)[o])
        _pcheck(fpolys[23][o + 1], _m_apply(x2_p, x1_p)[o])
        _pcheck(fpolys[24][o + 1], _pdot(q22_p, t_mat[o]))
        _pcheck(fpolys[25][o + 1], _pdot(q33_p, t_mat[o]))
        _pcheck(fpolys[27][o + 1], b23_p[o])
        _pcheck(fpolys[28][o + 1], _m_apply(x2_p, b23_p)[o])

    lit = _f32_hex

    def _emit_Tt_v(v0, v1, v2, out, pfx="    "):
        return [
            f"{pfx}const float {out}0 = fmaf({lit(T_B)}, fmaf({v2}, x9, -{v0} * x15), fmaf(-{lit(T_A)}, fmaf({v0}, x13, {v2} * x11), {lit(T_D)} * ({v1} * x10)));",
            f"{pfx}const float {out}1 = fmaf(-{lit(T_C)}, {v0} * x12, fmaf(-{lit(T_D)}, {v0} * x14, fmaf({lit(T_F)}, {v1} * x11, {lit(T_D)} * ({v2} * x10))));",
            f"{pfx}const float {out}2 = fmaf({lit(T_E)}, fmaf({v0}, x11, {v2} * x13), {lit(T_G)} * ({v1} * x12));",
            f"{pfx}const float {out}3 = fmaf({lit(T_D)}, fmaf({v0}, x10, {v2} * x14), fmaf({lit(T_F)}, {v1} * x13, -{lit(T_C)} * ({v2} * x12)));",
            f"{pfx}const float {out}4 = fmaf({lit(T_B)}, fmaf({v0}, x9, {v2} * x15), fmaf({lit(T_A)}, fmaf({v0}, x11, -{v2} * x13), {lit(T_D)} * ({v1} * x14)));",
        ]

    def _emit_dT_dx3(v0, v1, v2, q, pfx="    "):
        return [
            f"{pfx}dx9  = fmaf({lit(T_B)}, fmaf({v0}, {q}4, {v2} * {q}0), dx9);",
            f"{pfx}dx10 = fmaf({lit(T_D)}, fmaf({v0}, {q}3, fmaf({v1}, {q}0, {v2} * {q}1)), dx10);",
            f"{pfx}dx11 = fmaf({lit(T_A)}, fmaf({v0}, {q}4, -{v2} * {q}0), fmaf({lit(T_E)}, {v0} * {q}2, fmaf({lit(T_F)}, {v1} * {q}1, dx11)));",
            f"{pfx}dx12 = fmaf(-{lit(T_C)}, fmaf({v0}, {q}1, {v2} * {q}3), fmaf({lit(T_G)}, {v1} * {q}2, dx12));",
            f"{pfx}dx13 = fmaf(-{lit(T_A)}, fmaf({v0}, {q}0, {v2} * {q}4), fmaf({lit(T_E)}, {v2} * {q}2, fmaf({lit(T_F)}, {v1} * {q}3, dx13)));",
            f"{pfx}dx14 = fmaf({lit(T_D)}, fmaf(-{v0}, {q}1, fmaf({v1}, {q}4, {v2} * {q}3)), dx14);",
            f"{pfx}dx15 = fmaf({lit(T_B)}, fmaf(-{v0}, {q}0, {v2} * {q}4), dx15);",
        ]

    def _emit_M_v(q0, q1, q2, q3, q4, v0, v1, v2, out, pfx="    "):
        return [
            f"{pfx}const float {out}0 = fmaf({lit(MB)}, fmaf({q0}, {v2}, fmaf({q1}, {v1}, -{q4} * {v0})), -{lit(MA)} * ({q2} * {v0}));",
            f"{pfx}const float {out}1 = fmaf({lit(MB)}, fmaf({q1}, {v0}, {q3} * {v2}), {lit(2.0 * MA)} * ({q2} * {v1}));",
            f"{pfx}const float {out}2 = fmaf({lit(MB)}, fmaf({q0}, {v0}, fmaf({q3}, {v1}, {q4} * {v2})), -{lit(MA)} * ({q2} * {v2}));",
        ]

    def _emit_add_M_g_dx1(sc, q0, q1, q2, q3, q4, pfx="      "):
        return [
            f"{pfx}dx1 = fmaf({sc}, fmaf({lit(MB)}, fmaf({q0}, g3, fmaf({q1}, g2, -{q4} * g1)), -{lit(MA)} * ({q2} * g1)), dx1);",
            f"{pfx}dx2 = fmaf({sc}, fmaf({lit(MB)}, fmaf({q1}, g1, {q3} * g3), {lit(2.0 * MA)} * ({q2} * g2)), dx2);",
            f"{pfx}dx3 = fmaf({sc}, fmaf({lit(MB)}, fmaf({q0}, g1, fmaf({q3}, g2, {q4} * g3)), -{lit(MA)} * ({q2} * g3)), dx3);",
        ]

    loads_x = [
        f"  const float x{l * l + m} = __ldg(m{l} + ((int64_t)a * {2 * l + 1} + {m}) * C + c) * s;"
        for l in range(4) for m in range(2 * l + 1)
    ]
    head_so3 = [
        "  const int a = blockIdx.x, c = blockIdx.y * blockDim.x + threadIdx.x;",
        "  const bool active = c < C;",
        "  const float s = D ? 1.0f / (D[a] + 1.0f) : 1.0f;",
        "  const float* wr = w + (int64_t)sp[a] * w_stride + c;",
    ]

    # --- Forward kernel: gprod_fwd_so3_dd662f9d3a2b5b2b ---
    FS = [
        f'extern "C" __global__ void __launch_bounds__(128) gprod_fwd_so3_{sig}(',
        f"    {args_in}, {_ptr_args('y', range(2), const=False)},",
        "    const float* __restrict__ ro_w, double* __restrict__ energy) {",
    ] + head_so3 + ["  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;", "  if (active) {"] + loads_x + [
        "  {",
        "    const float x0_2 = x0 * x0;",
        f"    const float N1 = {lit(C1)} * fmaf(x3, x3, fmaf(x2, x2, x1 * x1));",
        f"    const float N2 = {lit(C2)} * fmaf(x8, x8, fmaf(x7, x7, fmaf(x6, x6, fmaf(x5, x5, x4 * x4))));",
        f"    const float N3 = {lit(C3)} * fmaf(x15, x15, fmaf(x14, x14, fmaf(x13, x13, fmaf(x12, x12, fmaf(x11, x11, fmaf(x10, x10, x9 * x9))))));",
        "    const float w0 = __ldg(wr + 0 * C), w1 = __ldg(wr + 1 * C), w2 = __ldg(wr + 2 * C);",
        "    const float w3 = __ldg(wr + 3 * C), w4 = __ldg(wr + 4 * C);",
        "    const float w5 = __ldg(wr + 5 * C), w6 = __ldg(wr + 6 * C);",
        "    const float w7 = __ldg(wr + 7 * C), w8 = __ldg(wr + 8 * C);",
        "    o0 = fmaf(fmaf(w8, x0, w7), N3, fmaf(fmaf(w6, x0, w5), N2, fmaf(fmaf(w4, x0, w3), N1, fmaf(fmaf(w2, x0, w1), x0_2, w0 * x0))));",
        "    const float w13 = __ldg(wr + 13 * C), w14 = __ldg(wr + 14 * C);",
        "    const float w15 = __ldg(wr + 15 * C), w16 = __ldg(wr + 16 * C);",
        "    const float w17 = __ldg(wr + 17 * C), w18 = __ldg(wr + 18 * C);",
        "    const float sv = fmaf(w17, N3, fmaf(w16, N2, fmaf(w15, N1, fmaf(w14, x0_2, fmaf(w18, x0, w13)))));",
        "    o1 = sv * x1; o2 = sv * x2; o3 = sv * x3;",
        "  }",
        "  {",
        f"    const float b0 = fmaf(-{lit(T_A)}, x4 * x13, fmaf(-{lit(T_B)}, x4 * x15, fmaf(-{lit(T_C)}, x5 * x12, fmaf(-{lit(T_D)}, x5 * x14, fmaf({lit(T_E)}, x6 * x11, fmaf({lit(T_D)}, x7 * x10, fmaf({lit(T_B)}, x8 * x9, {lit(T_A)} * (x8 * x11))))))));",
        f"    const float b1 = fmaf({lit(T_D)}, fmaf(x4, x10, x8 * x14), fmaf({lit(T_F)}, fmaf(x5, x11, x7 * x13), {lit(T_G)} * (x6 * x12)));",
        f"    const float b2 = fmaf({lit(T_B)}, x4 * x9, fmaf(-{lit(T_A)}, x4 * x11, fmaf({lit(T_D)}, x5 * x10, fmaf({lit(T_E)}, x6 * x13, fmaf(-{lit(T_C)}, x7 * x12, fmaf({lit(T_D)}, x7 * x14, fmaf(-{lit(T_A)}, x8 * x13, {lit(T_B)} * (x8 * x15))))))));",
        "    const float w11 = __ldg(wr + 11 * C), w19 = __ldg(wr + 19 * C), w23 = __ldg(wr + 23 * C);",
        "    const float w26 = __ldg(wr + 26 * C), w27 = __ldg(wr + 27 * C), w28 = __ldg(wr + 28 * C);",
        f"    o0 = fmaf(w11 * {lit(C1)}, fmaf(x1, b0, fmaf(x2, b1, x3 * b2)), o0);",
        "    const float w26_27 = fmaf(w26, x0, w27);",
        "    o1 = fmaf(w26_27, b0, o1); o2 = fmaf(w26_27, b1, o2); o3 = fmaf(w26_27, b2, o3);",
        "    const float w19_23 = fmaf(w19, x0, w23);",
        "    const float vx0 = fmaf(w28, b0, w19_23 * x1);",
        "    const float vx1 = fmaf(w28, b1, w19_23 * x2);",
        "    const float vx2 = fmaf(w28, b2, w19_23 * x3);",
    ] + _emit_M_v("x4", "x5", "x6", "x7", "x8", "vx0", "vx1", "vx2", "mv") + [
        "    o1 += mv0; o2 += mv1; o3 += mv2;",
        "  }",
        "  {",
        "    float qt0, qt1, qt2, qt3, qt4;",
        "    float qm0, qm1, qm2, qm3, qm4;",
        "    {",
        f"      const float q0 = {lit(S2)} * (x1 * x3);",
        f"      const float q1 = {lit(S2)} * (x1 * x2);",
        f"      const float q2 = fmaf({lit(C11_B)}, x2 * x2, -{lit(C11_A)} * fmaf(x1, x1, x3 * x3));",
        f"      const float q3 = {lit(S2)} * (x2 * x3);",
        f"      const float q4 = {lit(S2H)} * fmaf(x3, x3, -x1 * x1);",
        f"      const float a9 = __ldg(wr + 9 * C) * {lit(C2)}, w20 = __ldg(wr + 20 * C);",
        "      o0 = fmaf(a9, fmaf(q4, x8, fmaf(q3, x7, fmaf(q2, x6, fmaf(q1, x5, q0 * x4)))), o0);",
        "      qt0 = w20 * q0; qt1 = w20 * q1; qt2 = w20 * q2; qt3 = w20 * q3; qt4 = w20 * q4;",
        "    }",
        "    {",
        f"      const float q0 = fmaf({lit(Q22_B)}, x5 * x7, -{lit(Q22_A)} * (x4 * x6));",
        f"      const float q1 = fmaf({lit(Q22_B)}, fmaf(x4, x7, -x5 * x8), {lit(Q22_C)} * (x5 * x6));",
        f"      const float q2 = fmaf({lit(Q22_C)}, fmaf(x6, x6, -fmaf(x4, x4, x8 * x8)), {lit(Q22_D)} * fmaf(x5, x5, x7 * x7));",
        f"      const float q3 = fmaf({lit(Q22_B)}, fmaf(x4, x5, x7 * x8), {lit(Q22_C)} * (x6 * x7));",
        f"      const float q4 = fmaf({lit(Q22_E)}, fmaf(x7, x7, -x5 * x5), -{lit(Q22_A)} * (x6 * x8));",
        f"      const float a10 = __ldg(wr + 10 * C) * {lit(C2)}, w21 = __ldg(wr + 21 * C), w24 = __ldg(wr + 24 * C);",
        "      o0 = fmaf(a10, fmaf(q4, x8, fmaf(q3, x7, fmaf(q2, x6, fmaf(q1, x5, q0 * x4)))), o0);",
        "      qm0 = w21 * q0; qm1 = w21 * q1; qm2 = w21 * q2; qm3 = w21 * q3; qm4 = w21 * q4;",
        "      qt0 = fmaf(w24, q0, qt0); qt1 = fmaf(w24, q1, qt1); qt2 = fmaf(w24, q2, qt2); qt3 = fmaf(w24, q3, qt3); qt4 = fmaf(w24, q4, qt4);",
        "    }",
        "    {",
        f"      const float q0 = fmaf({lit(Q33_A)}, fmaf(x11, x15, -x9 * x13), fmaf(-{lit(Q33_B)}, x10 * x12, {lit(Q33_C)} * (x11 * x13)));",
        f"      const float q1 = fmaf({lit(Q33_D)}, fmaf(x9, x14, -x10 * x15), fmaf({lit(Q33_E)}, fmaf(x10, x13, -x11 * x14), {lit(Q33_F)} * (x11 * x12)));",
        f"      const float q2 = fmaf(-{lit(Q33_G)}, fmaf(x9, x9, x15 * x15), fmaf({lit(Q33_H)}, fmaf(x11, x11, x13 * x13), {lit(Q33_I)} * (x12 * x12)));",
        f"      const float q3 = fmaf({lit(Q33_D)}, fmaf(x9, x10, x14 * x15), fmaf({lit(Q33_E)}, fmaf(x10, x11, x13 * x14), {lit(Q33_F)} * (x12 * x13)));",
        f"      const float q4 = fmaf(-{lit(Q33_A)}, fmaf(x9, x11, x13 * x15), fmaf({lit(Q33_J)}, fmaf(x13, x13, -x11 * x11), -{lit(Q33_B)} * (x12 * x14)));",
        f"      const float a12 = __ldg(wr + 12 * C) * {lit(C2)}, w22 = __ldg(wr + 22 * C), w25 = __ldg(wr + 25 * C);",
        "      o0 = fmaf(a12, fmaf(q4, x8, fmaf(q3, x7, fmaf(q2, x6, fmaf(q1, x5, q0 * x4)))), o0);",
        "      qm0 = fmaf(w22, q0, qm0); qm1 = fmaf(w22, q1, qm1); qm2 = fmaf(w22, q2, qm2); qm3 = fmaf(w22, q3, qm3); qm4 = fmaf(w22, q4, qm4);",
        "      qt0 = fmaf(w25, q0, qt0); qt1 = fmaf(w25, q1, qt1); qt2 = fmaf(w25, q2, qt2); qt3 = fmaf(w25, q3, qt3); qt4 = fmaf(w25, q4, qt4);",
        "    }",
    ] + _emit_M_v("qm0", "qm1", "qm2", "qm3", "qm4", "x1", "x2", "x3", "mq") + [
        f"    o1 += mq0 + fmaf(-{lit(T_A)}, qt0 * x13, fmaf(-{lit(T_B)}, qt0 * x15, fmaf(-{lit(T_C)}, qt1 * x12, fmaf(-{lit(T_D)}, qt1 * x14, fmaf({lit(T_E)}, qt2 * x11, fmaf({lit(T_D)}, qt3 * x10, fmaf({lit(T_B)}, qt4 * x9, {lit(T_A)} * (qt4 * x11))))))));",
        f"    o2 += mq1 + fmaf({lit(T_D)}, fmaf(qt0, x10, qt4 * x14), fmaf({lit(T_F)}, fmaf(qt1, x11, qt3 * x13), {lit(T_G)} * (qt2 * x12)));",
        f"    o3 += mq2 + fmaf({lit(T_B)}, qt0 * x9, fmaf(-{lit(T_A)}, qt0 * x11, fmaf({lit(T_D)}, qt1 * x10, fmaf({lit(T_E)}, qt2 * x13, fmaf(-{lit(T_C)}, qt3 * x12, fmaf({lit(T_D)}, qt3 * x14, fmaf(-{lit(T_A)}, qt4 * x13, {lit(T_B)} * (qt4 * x15))))))));",
        "  }",
        "  y0[((int64_t)a * 1 + 0) * C + c] = o0;",
        "  y1[((int64_t)a * 3 + 0) * C + c] = o1;",
        "  y1[((int64_t)a * 3 + 1) * C + c] = o2;",
        "  y1[((int64_t)a * 3 + 2) * C + c] = o3;",
        "  }",
        "  if (ro_w) {",
        "    double e = active ? (double)o0 * (double)__ldg(ro_w + c) : 0.0;",
        "    #pragma unroll",
        "    for (int off = 16; off > 0; off >>= 1) e += loup_shfl_xor32(e, off);",
        "    __shared__ double s_e[4];",
        "    if ((threadIdx.x & 31) == 0) s_e[threadIdx.x >> 5] = e;",
        "    __syncthreads();",
        "    if (threadIdx.x == 0) {",
        "      double t = 0.0;",
        "      for (int i = 0; i < (int)(blockDim.x >> 5); ++i) t += s_e[i];",
        "      atomicAdd(energy, t);",
        "    }",
        "  }",
        "}",
    ]

    # --- Backward kernel helper (FP32 and _h2): staged stores free x0/dx0 after Phase 1 and x1..x8 after Phase 2c ---
    def _emit_bwd_so3(kname, h2):
        def _st(dm, lmul, midx, dxv, xv):
            idx = f"((int64_t)a * {lmul} + {midx}) * C + c"
            if h2:
                return f"  dot = fmaf({dxv}, {xv}, dot); loup_store_h2({dm}, {idx}, (int64_t)N * {lmul} * C, {dxv} * s);"
            return f"  dot = fmaf({dxv}, {xv}, dot); {dm}[{idx}] = {dxv} * s;"

        dm_args = _ptr_args("dm", range(4), const=False)
        L = [
            f'extern "C" __global__ void __launch_bounds__(128) {kname}(',
            f"    {args_in}, {_ptr_args('gin', range(2))},",
            f"    {dm_args}, float* __restrict__ dD, const float* __restrict__ gseed) {{",
        ] + head_so3 + ["  float dot = 0.0f;", "  if (active) {"] + loads_x + [
            "  float " + ", ".join(f"dx{i}" for i in range(16)) + ";",
            "  const float g0 = __ldg(gin0 + ((int64_t)a * 1 + 0) * C + c) + (gseed ? __ldg(gseed + c) : 0.0f);",
            "  const float g1 = __ldg(gin1 + ((int64_t)a * 3 + 0) * C + c);",
            "  const float g2 = __ldg(gin1 + ((int64_t)a * 3 + 1) * C + c);",
            "  const float g3 = __ldg(gin1 + ((int64_t)a * 3 + 2) * C + c);",
            "  {",
            "    const float x0_2 = x0 * x0;",
            f"    const float N1 = {lit(C1)} * fmaf(x3, x3, fmaf(x2, x2, x1 * x1));",
            f"    const float N2 = {lit(C2)} * fmaf(x8, x8, fmaf(x7, x7, fmaf(x6, x6, fmaf(x5, x5, x4 * x4))));",
            f"    const float N3 = {lit(C3)} * fmaf(x15, x15, fmaf(x14, x14, fmaf(x13, x13, fmaf(x12, x12, fmaf(x11, x11, fmaf(x10, x10, x9 * x9))))));",
            "    const float w0 = __ldg(wr + 0 * C), w1 = __ldg(wr + 1 * C), w2 = __ldg(wr + 2 * C);",
            "    const float w3 = __ldg(wr + 3 * C), w4 = __ldg(wr + 4 * C);",
            "    const float w5 = __ldg(wr + 5 * C), w6 = __ldg(wr + 6 * C);",
            "    const float w7 = __ldg(wr + 7 * C), w8 = __ldg(wr + 8 * C);",
            "    const float w13 = __ldg(wr + 13 * C), w14 = __ldg(wr + 14 * C);",
            "    const float w15 = __ldg(wr + 15 * C), w16 = __ldg(wr + 16 * C);",
            "    const float w17 = __ldg(wr + 17 * C), w18 = __ldg(wr + 18 * C);",
            "    const float gd = fmaf(g3, x3, fmaf(g2, x2, g1 * x1));",
            "    const float sv = fmaf(w17, N3, fmaf(w16, N2, fmaf(w15, N1, fmaf(w14, x0_2, fmaf(w18, x0, w13)))));",
            "    dx0 = fmaf(g0, fmaf(w8, N3, fmaf(w6, N2, fmaf(w4, N1, fmaf(3.0f * w2, x0_2, fmaf(2.0f * w1, x0, w0))))), fmaf(2.0f * w14, x0, w18) * gd);",
            f"    const float s1 = {lit(2.0 * C1)} * fmaf(g0, fmaf(w4, x0, w3), gd * w15);",
            f"    const float s2 = {lit(2.0 * C2)} * fmaf(g0, fmaf(w6, x0, w5), gd * w16);",
            f"    const float s3 = {lit(2.0 * C3)} * fmaf(g0, fmaf(w8, x0, w7), gd * w17);",
            "    dx1 = fmaf(s1, x1, sv * g1); dx2 = fmaf(s1, x2, sv * g2); dx3 = fmaf(s1, x3, sv * g3);",
            "    dx4 = s2 * x4; dx5 = s2 * x5; dx6 = s2 * x6; dx7 = s2 * x7; dx8 = s2 * x8;",
            "    dx9 = s3 * x9; dx10 = s3 * x10; dx11 = s3 * x11; dx12 = s3 * x12; dx13 = s3 * x13; dx14 = s3 * x14; dx15 = s3 * x15;",
            "  }",
            "  {",
            "    const float w11 = __ldg(wr + 11 * C), w19 = __ldg(wr + 19 * C), w23 = __ldg(wr + 23 * C);",
            "    const float w26 = __ldg(wr + 26 * C), w27 = __ldg(wr + 27 * C), w28 = __ldg(wr + 28 * C);",
            f"    const float b0 = fmaf(-{lit(T_A)}, x4 * x13, fmaf(-{lit(T_B)}, x4 * x15, fmaf(-{lit(T_C)}, x5 * x12, fmaf(-{lit(T_D)}, x5 * x14, fmaf({lit(T_E)}, x6 * x11, fmaf({lit(T_D)}, x7 * x10, fmaf({lit(T_B)}, x8 * x9, {lit(T_A)} * (x8 * x11))))))));",
            f"    const float b1 = fmaf({lit(T_D)}, fmaf(x4, x10, x8 * x14), fmaf({lit(T_F)}, fmaf(x5, x11, x7 * x13), {lit(T_G)} * (x6 * x12)));",
            f"    const float b2 = fmaf({lit(T_B)}, x4 * x9, fmaf(-{lit(T_A)}, x4 * x11, fmaf({lit(T_D)}, x5 * x10, fmaf({lit(T_E)}, x6 * x13, fmaf(-{lit(T_C)}, x7 * x12, fmaf({lit(T_D)}, x7 * x14, fmaf(-{lit(T_A)}, x8 * x13, {lit(T_B)} * (x8 * x15))))))));",
        ] + _emit_M_v("x4", "x5", "x6", "x7", "x8", "g1", "g2", "g3", "m2g") + [
            "    const float w19_23 = fmaf(w19, x0, w23);",
            "    const float w26_27 = fmaf(w26, x0, w27);",
            f"    const float c11 = (g0 * w11) * {lit(C1)};",
            "    dx0 = fmaf(w19, fmaf(x1, m2g0, fmaf(x2, m2g1, x3 * m2g2)), fmaf(w26, fmaf(g1, b0, fmaf(g2, b1, g3 * b2)), dx0));",
            "    dx1 = fmaf(w19_23, m2g0, fmaf(c11, b0, dx1));",
            "    dx2 = fmaf(w19_23, m2g1, fmaf(c11, b1, dx2));",
            "    dx3 = fmaf(w19_23, m2g2, fmaf(c11, b2, dx3));",
            "    const float vx0 = fmaf(w28, b0, w19_23 * x1);",
            "    const float vx1 = fmaf(w28, b1, w19_23 * x2);",
            "    const float vx2 = fmaf(w28, b2, w19_23 * x3);",
            f"    dx4 = fmaf({lit(MB)}, fmaf(g1, vx2, g3 * vx0), dx4);",
            f"    dx5 = fmaf({lit(MB)}, fmaf(g1, vx1, g2 * vx0), dx5);",
            f"    dx6 = fmaf({lit(MA)}, fmaf(2.0f * g2, vx1, -fmaf(g1, vx0, g3 * vx2)), dx6);",
            f"    dx7 = fmaf({lit(MB)}, fmaf(g2, vx2, g3 * vx1), dx7);",
            f"    dx8 = fmaf({lit(MB)}, fmaf(g3, vx2, -g1 * vx0), dx8);",
            "    const float u0 = fmaf(w28, m2g0, fmaf(w26_27, g1, c11 * x1));",
            "    const float u1 = fmaf(w28, m2g1, fmaf(w26_27, g2, c11 * x2));",
            "    const float u2 = fmaf(w28, m2g2, fmaf(w26_27, g3, c11 * x3));",
        ] + _emit_Tt_v("u0", "u1", "u2", "tu") + [
            "    dx4 += tu0; dx5 += tu1; dx6 += tu2; dx7 += tu3; dx8 += tu4;",
            f"    dx9  = fmaf({lit(T_B)}, fmaf(u0, x8, u2 * x4), dx9);",
            f"    dx10 = fmaf({lit(T_D)}, fmaf(u0, x7, fmaf(u1, x4, u2 * x5)), dx10);",
            f"    dx11 = fmaf({lit(T_A)}, fmaf(u0, x8, -u2 * x4), fmaf({lit(T_E)}, u0 * x6, fmaf({lit(T_F)}, u1 * x5, dx11)));",
            f"    dx12 = fmaf(-{lit(T_C)}, fmaf(u0, x5, u2 * x7), fmaf({lit(T_G)}, u1 * x6, dx12));",
            f"    dx13 = fmaf(-{lit(T_A)}, fmaf(u0, x4, u2 * x8), fmaf({lit(T_E)}, u2 * x6, fmaf({lit(T_F)}, u1 * x7, dx13)));",
            f"    dx14 = fmaf({lit(T_D)}, fmaf(-u0, x5, fmaf(u1, x8, u2 * x7)), dx14);",
            f"    dx15 = fmaf({lit(T_B)}, fmaf(-u0, x4, u2 * x8), dx15);",
            "  }",
            _st("dm0", 1, 0, "dx0", "x0"),
            "  {",
        ] + _emit_Tt_v("g1", "g2", "g3", "g13_") + [
            "    float dg13_0 = 0.0f, dg13_1 = 0.0f, dg13_2 = 0.0f, dg13_3 = 0.0f, dg13_4 = 0.0f;",
            "    {",
            f"      const float a9 = (g0 * __ldg(wr + 9 * C)) * {lit(C2)};",
            "      const float w20 = __ldg(wr + 20 * C);",
            f"      const float q0 = {lit(S2)} * (x1 * x3);",
            f"      const float q1 = {lit(S2)} * (x1 * x2);",
            f"      const float q2 = fmaf({lit(C11_B)}, x2 * x2, -{lit(C11_A)} * fmaf(x1, x1, x3 * x3));",
            f"      const float q3 = {lit(S2)} * (x2 * x3);",
            f"      const float q4 = {lit(S2H)} * fmaf(x3, x3, -x1 * x1);",
            "      dx4 = fmaf(a9, q0, dx4); dx5 = fmaf(a9, q1, dx5); dx6 = fmaf(a9, q2, dx6); dx7 = fmaf(a9, q3, dx7); dx8 = fmaf(a9, q4, dx8);",
            "      dg13_0 = fmaf(w20, q0, dg13_0); dg13_1 = fmaf(w20, q1, dg13_1); dg13_2 = fmaf(w20, q2, dg13_2); dg13_3 = fmaf(w20, q3, dg13_3); dg13_4 = fmaf(w20, q4, dg13_4);",
            "      const float dq0 = fmaf(a9, x4, w20 * g13_0);",
            "      const float dq1 = fmaf(a9, x5, w20 * g13_1);",
            "      const float dq2 = fmaf(a9, x6, w20 * g13_2);",
            "      const float dq3 = fmaf(a9, x7, w20 * g13_3);",
            "      const float dq4 = fmaf(a9, x8, w20 * g13_4);",
            f"      dx1 = fmaf({lit(S2)}, fmaf(dq0, x3, fmaf(dq1, x2, -dq4 * x1)), fmaf(-{lit(2.0 * C11_A)}, dq2 * x1, dx1));",
            f"      dx2 = fmaf({lit(S2)}, fmaf(dq1, x1, dq3 * x3), fmaf({lit(2.0 * C11_B)}, dq2 * x2, dx2));",
            f"      dx3 = fmaf({lit(S2)}, fmaf(dq0, x1, fmaf(dq3, x2, dq4 * x3)), fmaf(-{lit(2.0 * C11_A)}, dq2 * x3, dx3));",
            "    }",
            "    {",
            f"      const float a10 = (g0 * __ldg(wr + 10 * C)) * {lit(C2)};",
            "      const float w21 = __ldg(wr + 21 * C), w24 = __ldg(wr + 24 * C);",
            f"      const float q0 = fmaf({lit(Q22_B)}, x5 * x7, -{lit(Q22_A)} * (x4 * x6));",
            f"      const float q1 = fmaf({lit(Q22_B)}, fmaf(x4, x7, -x5 * x8), {lit(Q22_C)} * (x5 * x6));",
            f"      const float q2 = fmaf({lit(Q22_C)}, fmaf(x6, x6, -fmaf(x4, x4, x8 * x8)), {lit(Q22_D)} * fmaf(x5, x5, x7 * x7));",
            f"      const float q3 = fmaf({lit(Q22_B)}, fmaf(x4, x5, x7 * x8), {lit(Q22_C)} * (x6 * x7));",
            f"      const float q4 = fmaf({lit(Q22_E)}, fmaf(x7, x7, -x5 * x5), -{lit(Q22_A)} * (x6 * x8));",
            "      dx4 = fmaf(a10, q0, dx4); dx5 = fmaf(a10, q1, dx5); dx6 = fmaf(a10, q2, dx6); dx7 = fmaf(a10, q3, dx7); dx8 = fmaf(a10, q4, dx8);",
        ] + _emit_add_M_g_dx1("w21", "q0", "q1", "q2", "q3", "q4") + [
            "      dg13_0 = fmaf(w24, q0, dg13_0); dg13_1 = fmaf(w24, q1, dg13_1); dg13_2 = fmaf(w24, q2, dg13_2); dg13_3 = fmaf(w24, q3, dg13_3); dg13_4 = fmaf(w24, q4, dg13_4);",
            f"      const float dq0 = fmaf(a10, x4, fmaf(w21 * {lit(MB)}, fmaf(g1, x3, g3 * x1), w24 * g13_0));",
            f"      const float dq1 = fmaf(a10, x5, fmaf(w21 * {lit(MB)}, fmaf(g1, x2, g2 * x1), w24 * g13_1));",
            f"      const float dq2 = fmaf(a10, x6, fmaf(w21 * {lit(MA)}, fmaf(2.0f * g2, x2, -fmaf(g1, x1, g3 * x3)), w24 * g13_2));",
            f"      const float dq3 = fmaf(a10, x7, fmaf(w21 * {lit(MB)}, fmaf(g2, x3, g3 * x2), w24 * g13_3));",
            f"      const float dq4 = fmaf(a10, x8, fmaf(w21 * {lit(MB)}, fmaf(g3, x3, -g1 * x1), w24 * g13_4));",
            f"      dx4 = fmaf(-{lit(Q22_A)}, fmaf(dq0, x6, dq2 * x4), fmaf({lit(Q22_B)}, fmaf(dq1, x7, dq3 * x5), dx4));",
            f"      dx5 = fmaf({lit(Q22_B)}, fmaf(dq0, x7, fmaf(dq3, x4, fmaf(-dq1, x8, -dq4 * x5))), fmaf({lit(Q22_C)}, fmaf(dq1, x6, dq2 * x5), dx5));",
            f"      dx6 = fmaf(-{lit(Q22_A)}, fmaf(dq0, x4, fmaf(dq4, x8, -dq2 * x6)), fmaf({lit(Q22_C)}, fmaf(dq1, x5, dq3 * x7), dx6));",
            f"      dx7 = fmaf({lit(Q22_B)}, fmaf(dq0, x5, fmaf(dq1, x4, fmaf(dq3, x8, dq4 * x7))), fmaf({lit(Q22_C)}, fmaf(dq2, x7, dq3 * x6), dx7));",
            f"      dx8 = fmaf(-{lit(Q22_A)}, fmaf(dq2, x8, dq4 * x6), fmaf({lit(Q22_B)}, fmaf(-dq1, x5, dq3 * x7), dx8));",
            "    }",
            "    {",
            f"      const float a12 = (g0 * __ldg(wr + 12 * C)) * {lit(C2)};",
            "      const float w22 = __ldg(wr + 22 * C), w25 = __ldg(wr + 25 * C);",
            f"      const float q0 = fmaf({lit(Q33_A)}, fmaf(x11, x15, -x9 * x13), fmaf(-{lit(Q33_B)}, x10 * x12, {lit(Q33_C)} * (x11 * x13)));",
            f"      const float q1 = fmaf({lit(Q33_D)}, fmaf(x9, x14, -x10 * x15), fmaf({lit(Q33_E)}, fmaf(x10, x13, -x11 * x14), {lit(Q33_F)} * (x11 * x12)));",
            f"      const float q2 = fmaf(-{lit(Q33_G)}, fmaf(x9, x9, x15 * x15), fmaf({lit(Q33_H)}, fmaf(x11, x11, x13 * x13), {lit(Q33_I)} * (x12 * x12)));",
            f"      const float q3 = fmaf({lit(Q33_D)}, fmaf(x9, x10, x14 * x15), fmaf({lit(Q33_E)}, fmaf(x10, x11, x13 * x14), {lit(Q33_F)} * (x12 * x13)));",
            f"      const float q4 = fmaf(-{lit(Q33_A)}, fmaf(x9, x11, x13 * x15), fmaf({lit(Q33_J)}, fmaf(x13, x13, -x11 * x11), -{lit(Q33_B)} * (x12 * x14)));",
            "      dx4 = fmaf(a12, q0, dx4); dx5 = fmaf(a12, q1, dx5); dx6 = fmaf(a12, q2, dx6); dx7 = fmaf(a12, q3, dx7); dx8 = fmaf(a12, q4, dx8);",
        ] + _emit_add_M_g_dx1("w22", "q0", "q1", "q2", "q3", "q4") + [
            "      dg13_0 = fmaf(w25, q0, dg13_0); dg13_1 = fmaf(w25, q1, dg13_1); dg13_2 = fmaf(w25, q2, dg13_2); dg13_3 = fmaf(w25, q3, dg13_3); dg13_4 = fmaf(w25, q4, dg13_4);",
            f"      const float dq0 = fmaf(a12, x4, fmaf(w22 * {lit(MB)}, fmaf(g1, x3, g3 * x1), w25 * g13_0));",
            f"      const float dq1 = fmaf(a12, x5, fmaf(w22 * {lit(MB)}, fmaf(g1, x2, g2 * x1), w25 * g13_1));",
            f"      const float dq2 = fmaf(a12, x6, fmaf(w22 * {lit(MA)}, fmaf(2.0f * g2, x2, -fmaf(g1, x1, g3 * x3)), w25 * g13_2));",
            f"      const float dq3 = fmaf(a12, x7, fmaf(w22 * {lit(MB)}, fmaf(g2, x3, g3 * x2), w25 * g13_3));",
            f"      const float dq4 = fmaf(a12, x8, fmaf(w22 * {lit(MB)}, fmaf(g3, x3, -g1 * x1), w25 * g13_4));",
            f"      dx9  = fmaf(-{lit(Q33_A)}, fmaf(dq0, x13, dq4 * x11), fmaf({lit(Q33_D)}, fmaf(dq1, x14, dq3 * x10), fmaf(-{lit(2.0 * Q33_G)}, dq2 * x9, dx9)));",
            f"      dx10 = fmaf(-{lit(Q33_B)}, dq0 * x12, fmaf({lit(Q33_D)}, fmaf(dq3, x9, -dq1 * x15), fmaf({lit(Q33_E)}, fmaf(dq1, x13, dq3 * x11), dx10)));",
            f"      dx11 = fmaf({lit(Q33_A)}, fmaf(dq0, x15, -dq4 * x9), fmaf({lit(Q33_C)}, fmaf(dq0, x13, -dq4 * x11), fmaf({lit(Q33_E)}, fmaf(dq3, x10, -dq1 * x14), fmaf({lit(Q33_F)}, dq1 * x12, fmaf({lit(2.0 * Q33_H)}, dq2 * x11, dx11)))));",
            f"      dx12 = fmaf(-{lit(Q33_B)}, fmaf(dq0, x10, dq4 * x14), fmaf({lit(Q33_F)}, fmaf(dq1, x11, dq3 * x13), fmaf({lit(2.0 * Q33_I)}, dq2 * x12, dx12)));",
            f"      dx13 = fmaf(-{lit(Q33_A)}, fmaf(dq0, x9, dq4 * x15), fmaf({lit(Q33_C)}, fmaf(dq0, x11, dq4 * x13), fmaf({lit(Q33_E)}, fmaf(dq1, x10, dq3 * x14), fmaf({lit(Q33_F)}, dq3 * x12, fmaf({lit(2.0 * Q33_H)}, dq2 * x13, dx13)))));",
            f"      dx14 = fmaf({lit(Q33_D)}, fmaf(dq1, x9, dq3 * x15), fmaf({lit(Q33_E)}, fmaf(dq3, x13, -dq1 * x11), fmaf(-{lit(Q33_B)}, dq4 * x12, dx14)));",
            f"      dx15 = fmaf({lit(Q33_A)}, fmaf(dq0, x11, -dq4 * x13), fmaf({lit(Q33_D)}, fmaf(dq3, x14, -dq1 * x10), fmaf(-{lit(2.0 * Q33_G)}, dq2 * x15, dx15)));",
            "    }",
        ]
        for m_i, idx_i in enumerate((1, 2, 3)):
            L.append(_st("dm1", 3, m_i, f"dx{idx_i}", f"x{idx_i}"))
        for m_i, idx_i in enumerate((4, 5, 6, 7, 8)):
            L.append(_st("dm2", 5, m_i, f"dx{idx_i}", f"x{idx_i}"))
        L += _emit_dT_dx3("g1", "g2", "g3", "dg13_")
        L.append("  }")
        for m_i, idx_i in enumerate((9, 10, 11, 12, 13, 14, 15)):
            L.append(_st("dm3", 7, m_i, f"dx{idx_i}", f"x{idx_i}"))
        L += [
            "  }",
            "  if (dD) {",
            "    #pragma unroll",
            "    for (int off = 16; off > 0; off >>= 1) dot += loup_shfl_xor32(dot, off);",
            "    if ((threadIdx.x & 31) == 0) atomicAdd(dD + a, -s * dot);",
            "  }",
            "}",
        ]
        return "\n".join(L)

    out_text = "\n".join(FS) + "\n\n" + _emit_bwd_so3(f"gprod_bwd_so3_{sig}", False) + "\n"
    if dm_half:
        out_text += "\n" + _emit_bwd_so3(f"gprod_bwd_h2_so3_{sig}", True) + "\n"
    return out_text


def _emit_so3_00dc_lab_variants(sig, prog, feats, args_in, dm_half=False):
    """SO(3) Clebsch-Gordan block-collapsed gprod_fwd / gprod_bwd / gprod_bwd_h2 for 00dc9085957f7969
    (49 features, lmax_in=3, lmax_out=2, nu=3: OMOL-0, OFF23-M/L, POLAR-1-M/L).
    Extends dd662f9d's exact SO(3) collapse (norms, T(x3), M(q)/M*(u,v), Q11, Q22, Q33) to all 20
    l=2 features (29..48) using the symmetric polarized bilinear operator Q22_bilin(a, b) (where
    a . Q22_bilin(b, c) is totally symmetric by the (2x2->2) 3j symbol) plus staged early stores of
    dm0/dm1/dm2 before dQ33/dx3 and dT_dx3. Drops register pressure from 241-255 (2 blk/SM, spills
    on h2) down to 95-96 regs (5 blk/SM, 2.5x occ, 0 spills on sm_89/90/120) and 127 regs (4 blk/SM,
    2.0x occ, 0 spills on sm_80); forward drops from 128 regs (4 blk/SM) to 60-71 regs (7-8 blk/SM).
    Verifies exact polynomial identities for ALL 49 features against prog/feats at codegen time.
    """
    assert sig == "00dc9085957f7969" and len(feats) == 49

    node_vals = []

    def _get(u):
        return {(-1 - u,): 1.0} if u < 0 else node_vals[u]

    for op in prog.nodes:
        if op[0] == "mul":
            node_vals.append(_poly_mul(_get(op[1]), _get(op[2])))
        elif op[0] == "lin":
            acc: dict = defaultdict(float)
            for c, u in op[1]:
                _poly_add_scaled(acc, _get(u), _f32_val(c))
            node_vals.append({m: v for m, v in acc.items() if abs(v) > 1e-12})
        else:
            acc = defaultdict(float)
            for a_, b_ in op[1]:
                _poly_add_scaled(acc, _poly_mul(_get(a_), _get(b_)), 1.0)
            node_vals.append({m: v for m, v in acc.items() if abs(v) > 1e-12})
    fpolys = [{cc: _get(u) for cc, u in sorted((f or {}).items()) if u is not None} for f in feats]

    C1 = fpolys[3][0][(1, 1)]
    C2 = fpolys[5][0][(4, 4)]
    C3 = fpolys[7][0][(9, 9)]
    MA = _f32_val(0.3162277638912201)     # 1 / sqrt(10)
    MB = _f32_val(0.547722578048706)      # sqrt(3 / 10)
    S53 = _f32_val(1.29099440574646)      # sqrt(5 / 3)
    S2 = _f32_val(1.4142135381698608)     # sqrt(2)
    S2H = _f32_val(0.7071067690849304)    # sqrt(2) / 2
    C11_A = _f32_val(0.40824830532073975) # 1 / sqrt(6)
    C11_B = _f32_val(0.8164966106414795)  # 2 / sqrt(6)
    Q22_A = _f32_val(1.0690449476242065)  # 2 * sqrt(2 / 7)
    Q22_B = _f32_val(0.9258201122283936)  # sqrt(6 / 7)
    Q22_C = _f32_val(0.5345224738121033)  # sqrt(2 / 7)
    Q22_D = _f32_val(0.26726123690605164) # sqrt(2 / 7) / 2
    Q22_E = _f32_val(0.4629100561141968)  # sqrt(6 / 7) / 2
    Q33_A = _f32_val(0.48795002698898315) # sqrt(5 / 21)
    Q33_B = _f32_val(0.9759000539779663)  # 2 * sqrt(5 / 21)
    Q33_C = _f32_val(0.7559289336204529)  # 2 / sqrt(7)
    Q33_D = _f32_val(0.771516740322113)   # sqrt(25 / 42)
    Q33_E = _f32_val(0.5976142883300781)  # sqrt(5 / 14)
    Q33_F = _f32_val(0.30860671401023865) # sqrt(2 / 21)
    Q33_G = _f32_val(0.5455447435379028)  # 5 / sqrt(84)
    Q33_H = _f32_val(0.32732683420181274) # 3 / sqrt(84)
    Q33_I = _f32_val(0.4364357888698578)  # 4 / sqrt(84)
    Q33_J = _f32_val(0.37796446681022644) # 1 / sqrt(7)
    T_A = _f32_val(0.11952286213636398)   # sqrt(1 / 70)
    T_B = _f32_val(0.4629100561141968)    # sqrt(3 / 14)
    T_C = _f32_val(0.29277002811431885)   # sqrt(3 / 35)
    T_D = _f32_val(0.37796446681022644)   # sqrt(1 / 7)
    T_E = _f32_val(0.41403934359550476)   # sqrt(6 / 35)
    T_F = _f32_val(0.47809144854545593)   # sqrt(8 / 35)
    T_G = _f32_val(0.5070925354957581)    # sqrt(9 / 35)

    def _pcheck(p1, p2, tol=1e-6):
        keys = set(p1) | set(p2)
        err = max((abs(p1.get(k, 0.0) - p2.get(k, 0.0)) for k in keys), default=0.0)
        assert err < tol, f"SO(3) 00dc9085 polynomial verification failed: max_err={err}"

    def _pdot(a_list, b_list, sc=1.0):
        acc: dict = defaultdict(float)
        for pa, pb in zip(a_list, b_list):
            _poly_add_scaled(acc, _poly_mul(pa, pb), sc)
        return {m: v for m, v in acc.items() if abs(v) > 1e-12}

    def _pscale(p_list, sc):
        return [{m: v * sc for m, v in p.items()} for p in p_list]

    def _pmul_x0(p_list):
        return [_poly_mul({(0,): 1.0}, p) for p in p_list]

    def _m_apply(q_list, v_list):
        m00 = _pdot([q_list[2], q_list[4]], [{(): -MA}, {(): -MB}])
        m01 = _pdot([q_list[1]], [{(): MB}])
        m02 = _pdot([q_list[0]], [{(): MB}])
        m11 = _pdot([q_list[2]], [{(): 2.0 * MA}])
        m12 = _pdot([q_list[3]], [{(): MB}])
        m22 = _pdot([q_list[2], q_list[4]], [{(): -MA}, {(): MB}])
        return [_pdot([m00, m01, m02], v_list), _pdot([m01, m11, m12], v_list), _pdot([m02, m12, m22], v_list)]

    def _mstar(u_list, v_list):
        return [
            _pdot([u_list[0], u_list[2]], [v_list[2], v_list[0]], MB),
            _pdot([u_list[0], u_list[1]], [v_list[1], v_list[0]], MB),
            _pdot([u_list[1], u_list[0], u_list[2]],
                  [_pscale([v_list[1]], 2.0)[0], _pscale([v_list[0]], -1.0)[0], _pscale([v_list[2]], -1.0)[0]], MA),
            _pdot([u_list[1], u_list[2]], [v_list[2], v_list[1]], MB),
            _pdot([u_list[2], u_list[0]], [v_list[2], _pscale([v_list[0]], -1.0)[0]], MB),
        ]

    def _q22_bilin(a, b):
        return [
            _pdot([a[1], a[3], a[0], a[2]], [b[3], b[1], _pscale([b[2]], -Q22_A / Q22_B)[0], _pscale([b[0]], -Q22_A / Q22_B)[0]], 0.5 * Q22_B),
            _pdot([a[0], a[3], a[1], a[4], a[1], a[2]],
                  [_pscale([b[3]], 0.5 * Q22_B)[0], _pscale([b[0]], 0.5 * Q22_B)[0],
                   _pscale([b[4]], -0.5 * Q22_B)[0], _pscale([b[1]], -0.5 * Q22_B)[0],
                   _pscale([b[2]], 0.5 * Q22_C)[0], _pscale([b[1]], 0.5 * Q22_C)[0]]),
            _pdot([a[2], a[0], a[4], a[1], a[3]],
                  [_pscale([b[2]], Q22_C)[0], _pscale([b[0]], -Q22_C)[0], _pscale([b[4]], -Q22_C)[0],
                   _pscale([b[1]], Q22_D)[0], _pscale([b[3]], Q22_D)[0]]),
            _pdot([a[0], a[1], a[3], a[4], a[2], a[3]],
                  [_pscale([b[1]], 0.5 * Q22_B)[0], _pscale([b[0]], 0.5 * Q22_B)[0],
                   _pscale([b[4]], 0.5 * Q22_B)[0], _pscale([b[3]], 0.5 * Q22_B)[0],
                   _pscale([b[3]], 0.5 * Q22_C)[0], _pscale([b[2]], 0.5 * Q22_C)[0]]),
            _pdot([a[3], a[1], a[2], a[4]],
                  [_pscale([b[3]], Q22_E)[0], _pscale([b[1]], -Q22_E)[0],
                   _pscale([b[4]], -0.5 * Q22_A)[0], _pscale([b[2]], -0.5 * Q22_A)[0]]),
        ]

    # Verify all key algebraic identities across all 49 features (l=0, 1, 2)
    q11_p = [
        {(1, 3): S2},
        {(1, 2): S2},
        {(1, 1): -C11_A, (2, 2): C11_B, (3, 3): -C11_A},
        {(2, 3): S2},
        {(1, 1): -S2H, (3, 3): S2H},
    ]
    q22_p = [
        {(4, 6): -Q22_A, (5, 7): Q22_B},
        {(4, 7): Q22_B, (5, 6): Q22_C, (5, 8): -Q22_B},
        {(4, 4): -Q22_C, (5, 5): Q22_D, (6, 6): Q22_C, (7, 7): Q22_D, (8, 8): -Q22_C},
        {(4, 5): Q22_B, (6, 7): Q22_C, (7, 8): Q22_B},
        {(5, 5): -Q22_E, (6, 8): -Q22_A, (7, 7): Q22_E},
    ]
    q33_p = [
        {(9, 13): -Q33_A, (10, 12): -Q33_B, (11, 13): Q33_C, (11, 15): Q33_A},
        {(9, 14): Q33_D, (10, 13): Q33_E, (10, 15): -Q33_D, (11, 12): Q33_F, (11, 14): -Q33_E},
        {(9, 9): -Q33_G, (11, 11): Q33_H, (12, 12): Q33_I, (13, 13): Q33_H, (15, 15): -Q33_G},
        {(9, 10): Q33_D, (10, 11): Q33_E, (12, 13): Q33_F, (13, 14): Q33_E, (14, 15): Q33_D},
        {(9, 11): -Q33_A, (11, 11): -Q33_J, (12, 14): -Q33_B, (13, 13): Q33_J, (13, 15): -Q33_A},
    ]
    t_mat = [
        [{(13,): -T_A, (15,): -T_B}, {(12,): -T_C, (14,): -T_D}, {(11,): T_E}, {(10,): T_D}, {(9,): T_B, (11,): T_A}],
        [{(10,): T_D}, {(11,): T_F}, {(12,): T_G}, {(13,): T_F}, {(14,): T_D}],
        [{(9,): T_B, (11,): -T_A}, {(10,): T_D}, {(13,): T_E}, {(12,): -T_C, (14,): T_D}, {(13,): -T_A, (15,): T_B}],
    ]
    x1_p = [{(i,): 1.0} for i in range(1, 4)]
    x2_p = [{(i,): 1.0} for i in range(4, 9)]
    b12_p = _m_apply(x2_p, x1_p)
    b23_p = [_pdot(t_mat[o], x2_p) for o in range(3)]
    q13_p = [_pdot([t_mat[r][c] for r in range(3)], x1_p) for c in range(5)]
    _pcheck(fpolys[3][0], {(i, i): C1 for i in range(1, 4)})
    _pcheck(fpolys[5][0], {(i, i): C2 for i in range(4, 9)})
    _pcheck(fpolys[7][0], {(i, i): C3 for i in range(9, 16)})
    _pcheck(fpolys[9][0], _pdot(q11_p, x2_p, C2))
    _pcheck(fpolys[10][0], _pdot(q22_p, x2_p, C2))
    _pcheck(fpolys[11][0], _pdot(x1_p, b23_p, C1))
    _pcheck(fpolys[12][0], _pdot(q33_p, x2_p, C2))
    for o in range(3):
        _pcheck(fpolys[20][o + 1], _pdot(q11_p, t_mat[o]))
        _pcheck(fpolys[21][o + 1], _m_apply(q22_p, x1_p)[o])
        _pcheck(fpolys[22][o + 1], _m_apply(q33_p, x1_p)[o])
        _pcheck(fpolys[23][o + 1], b12_p[o])
        _pcheck(fpolys[24][o + 1], _pdot(q22_p, t_mat[o]))
        _pcheck(fpolys[25][o + 1], _pdot(q33_p, t_mat[o]))
        _pcheck(fpolys[27][o + 1], b23_p[o])
        _pcheck(fpolys[28][o + 1], _m_apply(x2_p, b23_p)[o])
    f43_p = _pscale(_mstar(b12_p, x1_p), S53)
    f44_p = _pscale(_mstar(b23_p, x1_p), S53)
    f45_p = _pscale([_pdot([t_mat[r][c] for r in range(3)], b12_p) for c in range(5)], S53)
    f46_p = _pscale([_pdot([t_mat[r][c] for r in range(3)], b23_p) for c in range(5)], S53)
    f47_p = _pscale(_q22_bilin(q13_p, x2_p), S53)
    f48_p = _q22_bilin(q33_p, x2_p)
    for m in range(5):
        _pcheck(fpolys[29][4 + m], x2_p[m])
        _pcheck(fpolys[30][4 + m], _pmul_x0(x2_p)[m])
        _pcheck(fpolys[31][4 + m], q11_p[m])
        _pcheck(fpolys[32][4 + m], _pscale(q13_p, S53)[m])
        _pcheck(fpolys[33][4 + m], q22_p[m])
        _pcheck(fpolys[34][4 + m], q33_p[m])
        _pcheck(fpolys[39][4 + m], _pmul_x0(q11_p)[m])
        _pcheck(fpolys[40][4 + m], _pmul_x0(_pscale(q13_p, S53))[m])
        _pcheck(fpolys[41][4 + m], _pmul_x0(q22_p)[m])
        _pcheck(fpolys[42][4 + m], _pmul_x0(q33_p)[m])
        _pcheck(fpolys[43][4 + m], f43_p[m])
        _pcheck(fpolys[44][4 + m], f44_p[m])
        _pcheck(fpolys[45][4 + m], f45_p[m])
        _pcheck(fpolys[46][4 + m], f46_p[m])
        _pcheck(fpolys[47][4 + m], f47_p[m])
        _pcheck(fpolys[48][4 + m], f48_p[m])

    lit = _f32_hex

    def _emit_T_q(q, out, pfx="    "):
        return [
            f"{pfx}const float {out}0 = fmaf(-{lit(T_A)}, {q}0 * x13, fmaf(-{lit(T_B)}, {q}0 * x15, fmaf(-{lit(T_C)}, {q}1 * x12, fmaf(-{lit(T_D)}, {q}1 * x14, fmaf({lit(T_E)}, {q}2 * x11, fmaf({lit(T_D)}, {q}3 * x10, fmaf({lit(T_B)}, {q}4 * x9, {lit(T_A)} * ({q}4 * x11))))))));",
            f"{pfx}const float {out}1 = fmaf({lit(T_D)}, fmaf({q}0, x10, {q}4 * x14), fmaf({lit(T_F)}, fmaf({q}1, x11, {q}3 * x13), {lit(T_G)} * ({q}2 * x12)));",
            f"{pfx}const float {out}2 = fmaf({lit(T_B)}, {q}0 * x9, fmaf(-{lit(T_A)}, {q}0 * x11, fmaf({lit(T_D)}, {q}1 * x10, fmaf({lit(T_E)}, {q}2 * x13, fmaf(-{lit(T_C)}, {q}3 * x12, fmaf({lit(T_D)}, {q}3 * x14, fmaf(-{lit(T_A)}, {q}4 * x13, {lit(T_B)} * ({q}4 * x15))))))));",
        ]

    def _emit_Tt_v(v0, v1, v2, out, pfx="    "):
        return [
            f"{pfx}const float {out}0 = fmaf({lit(T_B)}, fmaf({v2}, x9, -{v0} * x15), fmaf(-{lit(T_A)}, fmaf({v0}, x13, {v2} * x11), {lit(T_D)} * ({v1} * x10)));",
            f"{pfx}const float {out}1 = fmaf(-{lit(T_C)}, {v0} * x12, fmaf(-{lit(T_D)}, {v0} * x14, fmaf({lit(T_F)}, {v1} * x11, {lit(T_D)} * ({v2} * x10))));",
            f"{pfx}const float {out}2 = fmaf({lit(T_E)}, fmaf({v0}, x11, {v2} * x13), {lit(T_G)} * ({v1} * x12));",
            f"{pfx}const float {out}3 = fmaf({lit(T_D)}, fmaf({v0}, x10, {v2} * x14), fmaf({lit(T_F)}, {v1} * x13, -{lit(T_C)} * ({v2} * x12)));",
            f"{pfx}const float {out}4 = fmaf({lit(T_B)}, fmaf({v0}, x9, {v2} * x15), fmaf({lit(T_A)}, fmaf({v0}, x11, -{v2} * x13), {lit(T_D)} * ({v1} * x14)));",
        ]

    def _emit_dT_dx3(v0, v1, v2, q, pfx="    "):
        return [
            f"{pfx}dx9  = fmaf({lit(T_B)}, fmaf({v0}, {q}4, {v2} * {q}0), dx9);",
            f"{pfx}dx10 = fmaf({lit(T_D)}, fmaf({v0}, {q}3, fmaf({v1}, {q}0, {v2} * {q}1)), dx10);",
            f"{pfx}dx11 = fmaf({lit(T_A)}, fmaf({v0}, {q}4, -{v2} * {q}0), fmaf({lit(T_E)}, {v0} * {q}2, fmaf({lit(T_F)}, {v1} * {q}1, dx11)));",
            f"{pfx}dx12 = fmaf(-{lit(T_C)}, fmaf({v0}, {q}1, {v2} * {q}3), fmaf({lit(T_G)}, {v1} * {q}2, dx12));",
            f"{pfx}dx13 = fmaf(-{lit(T_A)}, fmaf({v0}, {q}0, {v2} * {q}4), fmaf({lit(T_E)}, {v2} * {q}2, fmaf({lit(T_F)}, {v1} * {q}3, dx13)));",
            f"{pfx}dx14 = fmaf({lit(T_D)}, fmaf(-{v0}, {q}1, fmaf({v1}, {q}4, {v2} * {q}3)), dx14);",
            f"{pfx}dx15 = fmaf({lit(T_B)}, fmaf(-{v0}, {q}0, {v2} * {q}4), dx15);",
        ]

    def _emit_M_v(q0, q1, q2, q3, q4, v0, v1, v2, out, pfx="    "):
        return [
            f"{pfx}const float {out}0 = fmaf({lit(MB)}, fmaf({q0}, {v2}, fmaf({q1}, {v1}, -{q4} * {v0})), -{lit(MA)} * ({q2} * {v0}));",
            f"{pfx}const float {out}1 = fmaf({lit(MB)}, fmaf({q1}, {v0}, {q3} * {v2}), {lit(2.0 * MA)} * ({q2} * {v1}));",
            f"{pfx}const float {out}2 = fmaf({lit(MB)}, fmaf({q0}, {v0}, fmaf({q3}, {v1}, {q4} * {v2})), -{lit(MA)} * ({q2} * {v2}));",
        ]

    def _emit_Q22_bilin(a, b, out, pfx="    "):
        return [
            f"{pfx}const float {out}0 = fmaf({lit(0.5*Q22_B)}, fmaf({a}1, {b}3, {a}3 * {b}1), -{lit(0.5*Q22_A)} * fmaf({a}0, {b}2, {a}2 * {b}0));",
            f"{pfx}const float {out}1 = fmaf({lit(0.5*Q22_B)}, fmaf({a}0, {b}3, fmaf({a}3, {b}0, -fmaf({a}1, {b}4, {a}4 * {b}1))), {lit(0.5*Q22_C)} * fmaf({a}1, {b}2, {a}2 * {b}1));",
            f"{pfx}const float {out}2 = fmaf({lit(Q22_C)}, fmaf({a}2, {b}2, -fmaf({a}0, {b}0, {a}4 * {b}4)), {lit(Q22_D)} * fmaf({a}1, {b}1, {a}3 * {b}3));",
            f"{pfx}const float {out}3 = fmaf({lit(0.5*Q22_B)}, fmaf({a}0, {b}1, fmaf({a}1, {b}0, fmaf({a}3, {b}4, {a}4 * {b}3))), {lit(0.5*Q22_C)} * fmaf({a}2, {b}3, {a}3 * {b}2));",
            f"{pfx}const float {out}4 = fmaf({lit(Q22_E)}, fmaf({a}3, {b}3, -{a}1 * {b}1), -{lit(0.5*Q22_A)} * fmaf({a}2, {b}4, {a}4 * {b}2));",
        ]

    loads_x = [
        f"  const float x{l * l + m} = __ldg(m{l} + ((int64_t)a * {2 * l + 1} + {m}) * C + c) * s;"
        for l in range(4) for m in range(2 * l + 1)
    ]
    head_so3 = [
        "  const int a = blockIdx.x, c = blockIdx.y * blockDim.x + threadIdx.x;",
        "  const bool active = c < C;",
        "  const float s = D ? 1.0f / (D[a] + 1.0f) : 1.0f;",
        "  const float* wr = w + (int64_t)sp[a] * w_stride + c;",
    ]

    # --- Forward kernel: gprod_fwd_so3_00dc9085957f7969 ---
    FS = [
        f'extern "C" __global__ void __launch_bounds__(128) gprod_fwd_so3_{sig}(',
        f"    {args_in}, {_ptr_args('y', range(3), const=False)},",
        "    const float* __restrict__ ro_w, double* __restrict__ energy) {",
    ] + head_so3 + [
        "  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f, o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f, o8 = 0.0f;",
        "  if (active) {",
    ] + loads_x + [
        "  {",
        "    const float x0_2 = x0 * x0;",
        f"    const float N1 = {lit(C1)} * fmaf(x3, x3, fmaf(x2, x2, x1 * x1));",
        f"    const float N2 = {lit(C2)} * fmaf(x8, x8, fmaf(x7, x7, fmaf(x6, x6, fmaf(x5, x5, x4 * x4))));",
        f"    const float N3 = {lit(C3)} * fmaf(x15, x15, fmaf(x14, x14, fmaf(x13, x13, fmaf(x12, x12, fmaf(x11, x11, fmaf(x10, x10, x9 * x9))))));",
        "    const float w0 = __ldg(wr + 0 * C), w1 = __ldg(wr + 1 * C), w2 = __ldg(wr + 2 * C);",
        "    const float w3 = __ldg(wr + 3 * C), w4 = __ldg(wr + 4 * C);",
        "    const float w5 = __ldg(wr + 5 * C), w6 = __ldg(wr + 6 * C);",
        "    const float w7 = __ldg(wr + 7 * C), w8 = __ldg(wr + 8 * C);",
        "    o0 = fmaf(fmaf(w8, x0, w7), N3, fmaf(fmaf(w6, x0, w5), N2, fmaf(fmaf(w4, x0, w3), N1, fmaf(w2, x0 * x0_2, fmaf(w1, x0_2, w0 * x0)))));",
        "    const float sv1 = fmaf(__ldg(wr + 17 * C), N3, fmaf(__ldg(wr + 16 * C), N2, fmaf(__ldg(wr + 15 * C), N1, fmaf(__ldg(wr + 14 * C), x0_2, fmaf(__ldg(wr + 18 * C), x0, __ldg(wr + 13 * C))))));",
        "    o1 = sv1 * x1; o2 = sv1 * x2; o3 = sv1 * x3;",
        "    const float sv2 = fmaf(__ldg(wr + 38 * C), N3, fmaf(__ldg(wr + 37 * C), N2, fmaf(__ldg(wr + 36 * C), N1, fmaf(__ldg(wr + 35 * C), x0_2, fmaf(__ldg(wr + 30 * C), x0, __ldg(wr + 29 * C))))));",
        "    o4 = sv2 * x4; o5 = sv2 * x5; o6 = sv2 * x6; o7 = sv2 * x7; o8 = sv2 * x8;",
        "  }",
        "  {",
    ] + _emit_M_v("x4", "x5", "x6", "x7", "x8", "x1", "x2", "x3", "b12_") + [
        f"    const float b23_0 = fmaf(-{lit(T_A)}, x4 * x13, fmaf(-{lit(T_B)}, x4 * x15, fmaf(-{lit(T_C)}, x5 * x12, fmaf(-{lit(T_D)}, x5 * x14, fmaf({lit(T_E)}, x6 * x11, fmaf({lit(T_D)}, x7 * x10, fmaf({lit(T_B)}, x8 * x9, {lit(T_A)} * (x8 * x11))))))));",
        f"    const float b23_1 = fmaf({lit(T_D)}, fmaf(x4, x10, x8 * x14), fmaf({lit(T_F)}, fmaf(x5, x11, x7 * x13), {lit(T_G)} * (x6 * x12)));",
        f"    const float b23_2 = fmaf({lit(T_B)}, x4 * x9, fmaf(-{lit(T_A)}, x4 * x11, fmaf({lit(T_D)}, x5 * x10, fmaf({lit(T_E)}, x6 * x13, fmaf(-{lit(T_C)}, x7 * x12, fmaf({lit(T_D)}, x7 * x14, fmaf(-{lit(T_A)}, x8 * x13, {lit(T_B)} * (x8 * x15))))))));",
        f"    o0 = fmaf(__ldg(wr + 11 * C) * {lit(C1)}, fmaf(x1, b23_0, fmaf(x2, b23_1, x3 * b23_2)), o0);",
        "    const float c12 = fmaf(__ldg(wr + 19 * C), x0, __ldg(wr + 23 * C));",
        "    const float c23 = fmaf(__ldg(wr + 26 * C), x0, __ldg(wr + 27 * C));",
        "    const float w28 = __ldg(wr + 28 * C);",
    ] + _emit_M_v("x4", "x5", "x6", "x7", "x8", "b23_0", "b23_1", "b23_2", "m2b_") + [
        "    o1 = fmaf(c12, b12_0, fmaf(c23, b23_0, fmaf(w28, m2b_0, o1)));",
        "    o2 = fmaf(c12, b12_1, fmaf(c23, b23_1, fmaf(w28, m2b_1, o2)));",
        "    o3 = fmaf(c12, b12_2, fmaf(c23, b23_2, fmaf(w28, m2b_2, o3)));",
        f"    const float w43 = __ldg(wr + 43 * C) * {lit(S53)}, w44 = __ldg(wr + 44 * C) * {lit(S53)};",
        "    const float v43_0 = fmaf(w43, b12_0, w44 * b23_0);",
        "    const float v43_1 = fmaf(w43, b12_1, w44 * b23_1);",
        "    const float v43_2 = fmaf(w43, b12_2, w44 * b23_2);",
        f"    o4 = fmaf({lit(MB)}, fmaf(v43_0, x3, v43_2 * x1), o4);",
        f"    o5 = fmaf({lit(MB)}, fmaf(v43_0, x2, v43_1 * x1), o5);",
        f"    o6 = fmaf({lit(MA)}, fmaf(2.0f * v43_1, x2, -fmaf(v43_0, x1, v43_2 * x3)), o6);",
        f"    o7 = fmaf({lit(MB)}, fmaf(v43_1, x3, v43_2 * x2), o7);",
        f"    o8 = fmaf({lit(MB)}, fmaf(v43_2, x3, -v43_0 * x1), o8);",
        f"    const float w45 = __ldg(wr + 45 * C) * {lit(S53)}, w46 = __ldg(wr + 46 * C) * {lit(S53)};",
        "    const float v45_0 = fmaf(w45, b12_0, w46 * b23_0);",
        "    const float v45_1 = fmaf(w45, b12_1, w46 * b23_1);",
        "    const float v45_2 = fmaf(w45, b12_2, w46 * b23_2);",
    ] + _emit_Tt_v("v45_0", "v45_1", "v45_2", "tv45_") + [
        "    o4 += tv45_0; o5 += tv45_1; o6 += tv45_2; o7 += tv45_3; o8 += tv45_4;",
        "  }",
        "  {",
        "    {",
    ] + _emit_Tt_v("x1", "x2", "x3", "q13_", "      ") + [
        f"      const float c32 = {lit(S53)} * fmaf(__ldg(wr + 40 * C), x0, __ldg(wr + 32 * C));",
        f"      const float c47 = {lit(S53)} * __ldg(wr + 47 * C);",
        "      o4 = fmaf(c32, q13_0, o4); o5 = fmaf(c32, q13_1, o5); o6 = fmaf(c32, q13_2, o6); o7 = fmaf(c32, q13_3, o7); o8 = fmaf(c32, q13_4, o8);",
        f"      o4 = fmaf(c47, fmaf({lit(0.5*Q22_B)}, fmaf(q13_1, x7, q13_3 * x5), -{lit(0.5*Q22_A)} * fmaf(q13_0, x6, q13_2 * x4)), o4);",
        f"      o5 = fmaf(c47, fmaf({lit(0.5*Q22_B)}, fmaf(q13_0, x7, fmaf(q13_3, x4, -fmaf(q13_1, x8, q13_4 * x5))), {lit(0.5*Q22_C)} * fmaf(q13_1, x6, q13_2 * x5)), o5);",
        f"      o6 = fmaf(c47, fmaf({lit(Q22_C)}, fmaf(q13_2, x6, -fmaf(q13_0, x4, q13_4 * x8)), {lit(Q22_D)} * fmaf(q13_1, x5, q13_3 * x7)), o6);",
        f"      o7 = fmaf(c47, fmaf({lit(0.5*Q22_B)}, fmaf(q13_0, x5, fmaf(q13_1, x4, fmaf(q13_3, x8, q13_4 * x7))), {lit(0.5*Q22_C)} * fmaf(q13_2, x7, q13_3 * x6)), o7);",
        f"      o8 = fmaf(c47, fmaf({lit(Q22_E)}, fmaf(q13_3, x7, -q13_1 * x5), -{lit(0.5*Q22_A)} * fmaf(q13_2, x8, q13_4 * x6)), o8);",
        "    }",
        "    float qt0, qt1, qt2, qt3, qt4;",
        "    float qm0, qm1, qm2, qm3, qm4;",
        "    {",
        f"      const float q0 = {lit(S2)} * (x1 * x3);",
        f"      const float q1 = {lit(S2)} * (x1 * x2);",
        f"      const float q2 = fmaf({lit(C11_B)}, x2 * x2, -{lit(C11_A)} * fmaf(x1, x1, x3 * x3));",
        f"      const float q3 = {lit(S2)} * (x2 * x3);",
        f"      const float q4 = {lit(S2H)} * fmaf(x3, x3, -x1 * x1);",
        f"      o0 = fmaf(__ldg(wr + 9 * C) * {lit(C2)}, fmaf(x4, q0, fmaf(x5, q1, fmaf(x6, q2, fmaf(x7, q3, x8 * q4)))), o0);",
        "      const float w20 = __ldg(wr + 20 * C);",
        "      qt0 = w20 * q0; qt1 = w20 * q1; qt2 = w20 * q2; qt3 = w20 * q3; qt4 = w20 * q4;",
        "      const float c31 = fmaf(__ldg(wr + 39 * C), x0, __ldg(wr + 31 * C));",
        "      o4 = fmaf(c31, q0, o4); o5 = fmaf(c31, q1, o5); o6 = fmaf(c31, q2, o6); o7 = fmaf(c31, q3, o7); o8 = fmaf(c31, q4, o8);",
        "    }",
        "    {",
        f"      const float q0 = fmaf({lit(Q22_B)}, x5 * x7, -{lit(Q22_A)} * (x4 * x6));",
        f"      const float q1 = fmaf({lit(Q22_B)}, fmaf(x4, x7, -x5 * x8), {lit(Q22_C)} * (x5 * x6));",
        f"      const float q2 = fmaf({lit(Q22_C)}, fmaf(x6, x6, -fmaf(x4, x4, x8 * x8)), {lit(Q22_D)} * fmaf(x5, x5, x7 * x7));",
        f"      const float q3 = fmaf({lit(Q22_B)}, fmaf(x4, x5, x7 * x8), {lit(Q22_C)} * (x6 * x7));",
        f"      const float q4 = fmaf({lit(Q22_E)}, fmaf(x7, x7, -x5 * x5), -{lit(Q22_A)} * (x6 * x8));",
        f"      o0 = fmaf(__ldg(wr + 10 * C) * {lit(C2)}, fmaf(x4, q0, fmaf(x5, q1, fmaf(x6, q2, fmaf(x7, q3, x8 * q4)))), o0);",
        "      const float w21 = __ldg(wr + 21 * C), w24 = __ldg(wr + 24 * C);",
        "      qm0 = w21 * q0; qm1 = w21 * q1; qm2 = w21 * q2; qm3 = w21 * q3; qm4 = w21 * q4;",
        "      qt0 = fmaf(w24, q0, qt0); qt1 = fmaf(w24, q1, qt1); qt2 = fmaf(w24, q2, qt2); qt3 = fmaf(w24, q3, qt3); qt4 = fmaf(w24, q4, qt4);",
        "      const float c33 = fmaf(__ldg(wr + 41 * C), x0, __ldg(wr + 33 * C));",
        "      o4 = fmaf(c33, q0, o4); o5 = fmaf(c33, q1, o5); o6 = fmaf(c33, q2, o6); o7 = fmaf(c33, q3, o7); o8 = fmaf(c33, q4, o8);",
        "    }",
        "    {",
        f"      const float q0 = fmaf({lit(Q33_A)}, fmaf(x11, x15, -x9 * x13), fmaf(-{lit(Q33_B)}, x10 * x12, {lit(Q33_C)} * (x11 * x13)));",
        f"      const float q1 = fmaf({lit(Q33_D)}, fmaf(x9, x14, -x10 * x15), fmaf({lit(Q33_E)}, fmaf(x10, x13, -x11 * x14), {lit(Q33_F)} * (x11 * x12)));",
        f"      const float q2 = fmaf(-{lit(Q33_G)}, fmaf(x9, x9, x15 * x15), fmaf({lit(Q33_H)}, fmaf(x11, x11, x13 * x13), {lit(Q33_I)} * (x12 * x12)));",
        f"      const float q3 = fmaf({lit(Q33_D)}, fmaf(x9, x10, x14 * x15), fmaf({lit(Q33_E)}, fmaf(x10, x11, x13 * x14), {lit(Q33_F)} * (x12 * x13)));",
        f"      const float q4 = fmaf(-{lit(Q33_A)}, fmaf(x9, x11, x13 * x15), fmaf({lit(Q33_J)}, fmaf(x13, x13, -x11 * x11), -{lit(Q33_B)} * (x12 * x14)));",
        f"      o0 = fmaf(__ldg(wr + 12 * C) * {lit(C2)}, fmaf(x4, q0, fmaf(x5, q1, fmaf(x6, q2, fmaf(x7, q3, x8 * q4)))), o0);",
        "      const float w22 = __ldg(wr + 22 * C), w25 = __ldg(wr + 25 * C);",
        "      qm0 = fmaf(w22, q0, qm0); qm1 = fmaf(w22, q1, qm1); qm2 = fmaf(w22, q2, qm2); qm3 = fmaf(w22, q3, qm3); qm4 = fmaf(w22, q4, qm4);",
        "      qt0 = fmaf(w25, q0, qt0); qt1 = fmaf(w25, q1, qt1); qt2 = fmaf(w25, q2, qt2); qt3 = fmaf(w25, q3, qt3); qt4 = fmaf(w25, q4, qt4);",
        "      const float c34 = fmaf(__ldg(wr + 42 * C), x0, __ldg(wr + 34 * C));",
        "      const float w48 = __ldg(wr + 48 * C);",
        "      o4 = fmaf(c34, q0, o4); o5 = fmaf(c34, q1, o5); o6 = fmaf(c34, q2, o6); o7 = fmaf(c34, q3, o7); o8 = fmaf(c34, q4, o8);",
        f"      o4 = fmaf(w48, fmaf({lit(0.5*Q22_B)}, fmaf(q1, x7, q3 * x5), -{lit(0.5*Q22_A)} * fmaf(q0, x6, q2 * x4)), o4);",
        f"      o5 = fmaf(w48, fmaf({lit(0.5*Q22_B)}, fmaf(q0, x7, fmaf(q3, x4, -fmaf(q1, x8, q4 * x5))), {lit(0.5*Q22_C)} * fmaf(q1, x6, q2 * x5)), o5);",
        f"      o6 = fmaf(w48, fmaf({lit(Q22_C)}, fmaf(q2, x6, -fmaf(q0, x4, q4 * x8)), {lit(Q22_D)} * fmaf(q1, x5, q3 * x7)), o6);",
        f"      o7 = fmaf(w48, fmaf({lit(0.5*Q22_B)}, fmaf(q0, x5, fmaf(q1, x4, fmaf(q3, x8, q4 * x7))), {lit(0.5*Q22_C)} * fmaf(q2, x7, q3 * x6)), o7);",
        f"      o8 = fmaf(w48, fmaf({lit(Q22_E)}, fmaf(q3, x7, -q1 * x5), -{lit(0.5*Q22_A)} * fmaf(q2, x8, q4 * x6)), o8);",
        "    }",
        "    y0[((int64_t)a * 1 + 0) * C + c] = o0;",
        "    y2[((int64_t)a * 5 + 0) * C + c] = o4;",
        "    y2[((int64_t)a * 5 + 1) * C + c] = o5;",
        "    y2[((int64_t)a * 5 + 2) * C + c] = o6;",
        "    y2[((int64_t)a * 5 + 3) * C + c] = o7;",
        "    y2[((int64_t)a * 5 + 4) * C + c] = o8;",
    ] + _emit_M_v("qm0", "qm1", "qm2", "qm3", "qm4", "x1", "x2", "x3", "mqm_") + _emit_T_q("qt", "tqt_") + [
        "    o1 += mqm_0 + tqt_0; o2 += mqm_1 + tqt_1; o3 += mqm_2 + tqt_2;",
        "  }",
        "  y1[((int64_t)a * 3 + 0) * C + c] = o1;",
        "  y1[((int64_t)a * 3 + 1) * C + c] = o2;",
        "  y1[((int64_t)a * 3 + 2) * C + c] = o3;",
        "  }",
        "  if (ro_w) {",
        "    double e = active ? (double)o0 * (double)__ldg(ro_w + c) : 0.0;",
        "    #pragma unroll",
        "    for (int off = 16; off > 0; off >>= 1) e += loup_shfl_xor32(e, off);",
        "    __shared__ double s_e[4];",
        "    if ((threadIdx.x & 31) == 0) s_e[threadIdx.x >> 5] = e;",
        "    __syncthreads();",
        "    if (threadIdx.x == 0) {",
        "      double t = 0.0;",
        "      for (int i = 0; i < (int)(blockDim.x >> 5); ++i) t += s_e[i];",
        "      atomicAdd(energy, t);",
        "    }",
        "  }",
        "}",
    ]

    # --- Backward kernels (FP32 and h2) ---
    def _emit_bwd_so3_00dc(name, h2_out):
        def _st(l, m, var, pfx="      "):
            idx = f"((int64_t)a * {2 * l + 1} + {m}) * C + c"
            xi = f"x{l * l + m}"
            if h2_out:
                return f"{pfx}dot = fmaf({var}, {xi}, dot); loup_store_h2(dm{l}, {idx}, (int64_t)N * {2 * l + 1} * C, {var} * s);"
            return f"{pfx}dot = fmaf({var}, {xi}, dot); dm{l}[{idx}] = {var} * s;"

        L = [
            f'extern "C" __global__ void __launch_bounds__(128) {name}(',
            f"    {args_in}, {_ptr_args('gin', range(3))},",
            f"    {_ptr_args('dm', range(4), const=False)}, float* __restrict__ dD, const float* __restrict__ gseed) {{",
        ] + head_so3 + ["  float dot = 0.0f;", "  if (active) {"] + loads_x + [
            "  float dx0, dx1, dx2, dx3, dx4, dx5, dx6, dx7, dx8, s3_init;",
            "  const float g0 = __ldg(gin0 + ((int64_t)a * 1 + 0) * C + c) + (gseed ? __ldg(gseed + c) : 0.0f);",
            "  const float g1 = __ldg(gin1 + ((int64_t)a * 3 + 0) * C + c);",
            "  const float g2 = __ldg(gin1 + ((int64_t)a * 3 + 1) * C + c);",
            "  const float g3 = __ldg(gin1 + ((int64_t)a * 3 + 2) * C + c);",
            "  const float h0 = __ldg(gin2 + ((int64_t)a * 5 + 0) * C + c);",
            "  const float h1 = __ldg(gin2 + ((int64_t)a * 5 + 1) * C + c);",
            "  const float h2 = __ldg(gin2 + ((int64_t)a * 5 + 2) * C + c);",
            "  const float h3 = __ldg(gin2 + ((int64_t)a * 5 + 3) * C + c);",
            "  const float h4 = __ldg(gin2 + ((int64_t)a * 5 + 4) * C + c);",
            "  {",
            "    const float x0_2 = x0 * x0;",
            f"    const float N1 = {lit(C1)} * fmaf(x3, x3, fmaf(x2, x2, x1 * x1));",
            f"    const float N2 = {lit(C2)} * fmaf(x8, x8, fmaf(x7, x7, fmaf(x6, x6, fmaf(x5, x5, x4 * x4))));",
            f"    const float N3 = {lit(C3)} * fmaf(x15, x15, fmaf(x14, x14, fmaf(x13, x13, fmaf(x12, x12, fmaf(x11, x11, fmaf(x10, x10, x9 * x9))))));",
            "    const float w0 = __ldg(wr + 0 * C), w1 = __ldg(wr + 1 * C), w2 = __ldg(wr + 2 * C);",
            "    const float w3 = __ldg(wr + 3 * C), w4 = __ldg(wr + 4 * C);",
            "    const float w5 = __ldg(wr + 5 * C), w6 = __ldg(wr + 6 * C);",
            "    const float w7 = __ldg(wr + 7 * C), w8 = __ldg(wr + 8 * C);",
            "    const float w13 = __ldg(wr + 13 * C), w14 = __ldg(wr + 14 * C);",
            "    const float w15 = __ldg(wr + 15 * C), w16 = __ldg(wr + 16 * C);",
            "    const float w17 = __ldg(wr + 17 * C), w18 = __ldg(wr + 18 * C);",
            "    const float w29 = __ldg(wr + 29 * C), w30 = __ldg(wr + 30 * C), w35 = __ldg(wr + 35 * C);",
            "    const float w36 = __ldg(wr + 36 * C), w37 = __ldg(wr + 37 * C), w38 = __ldg(wr + 38 * C);",
            "    const float gd1 = fmaf(g3, x3, fmaf(g2, x2, g1 * x1));",
            "    const float gd2 = fmaf(h4, x8, fmaf(h3, x7, fmaf(h2, x6, fmaf(h1, x5, h0 * x4))));",
            "    const float sv1 = fmaf(w17, N3, fmaf(w16, N2, fmaf(w15, N1, fmaf(w14, x0_2, fmaf(w18, x0, w13)))));",
            "    const float sv2 = fmaf(w38, N3, fmaf(w37, N2, fmaf(w36, N1, fmaf(w35, x0_2, fmaf(w30, x0, w29)))));",
            "    dx0 = fmaf(g0, fmaf(w8, N3, fmaf(w6, N2, fmaf(w4, N1, fmaf(3.0f * w2, x0_2, fmaf(2.0f * w1, x0, w0))))),",
            "               fmaf(fmaf(2.0f * w14, x0, w18), gd1, fmaf(2.0f * w35, x0, w30) * gd2));",
            f"    const float s1 = {lit(2.0 * C1)} * fmaf(g0, fmaf(w4, x0, w3), fmaf(gd1, w15, gd2 * w36));",
            f"    const float s2 = {lit(2.0 * C2)} * fmaf(g0, fmaf(w6, x0, w5), fmaf(gd1, w16, gd2 * w37));",
            f"    s3_init = {lit(2.0 * C3)} * fmaf(g0, fmaf(w8, x0, w7), fmaf(gd1, w17, gd2 * w38));",
            "    dx1 = fmaf(s1, x1, sv1 * g1); dx2 = fmaf(s1, x2, sv1 * g2); dx3 = fmaf(s1, x3, sv1 * g3);",
            "    dx4 = fmaf(s2, x4, sv2 * h0); dx5 = fmaf(s2, x5, sv2 * h1); dx6 = fmaf(s2, x6, sv2 * h2); dx7 = fmaf(s2, x7, sv2 * h3); dx8 = fmaf(s2, x8, sv2 * h4);",
            "  }",
            "  float dx9 = s3_init * x9, dx10 = s3_init * x10, dx11 = s3_init * x11, dx12 = s3_init * x12;",
            "  float dx13 = s3_init * x13, dx14 = s3_init * x14, dx15 = s3_init * x15;",
            "  {",
            "    const float w11 = __ldg(wr + 11 * C), w19 = __ldg(wr + 19 * C), w23 = __ldg(wr + 23 * C);",
            "    const float w26 = __ldg(wr + 26 * C), w27 = __ldg(wr + 27 * C), w28 = __ldg(wr + 28 * C);",
            "    const float w43 = __ldg(wr + 43 * C), w44 = __ldg(wr + 44 * C);",
            "    const float w45 = __ldg(wr + 45 * C), w46 = __ldg(wr + 46 * C);",
        ] + _emit_M_v("x4", "x5", "x6", "x7", "x8", "x1", "x2", "x3", "b12_") + [
            f"    const float b23_0 = fmaf(-{lit(T_A)}, x4 * x13, fmaf(-{lit(T_B)}, x4 * x15, fmaf(-{lit(T_C)}, x5 * x12, fmaf(-{lit(T_D)}, x5 * x14, fmaf({lit(T_E)}, x6 * x11, fmaf({lit(T_D)}, x7 * x10, fmaf({lit(T_B)}, x8 * x9, {lit(T_A)} * (x8 * x11))))))));",
            f"    const float b23_1 = fmaf({lit(T_D)}, fmaf(x4, x10, x8 * x14), fmaf({lit(T_F)}, fmaf(x5, x11, x7 * x13), {lit(T_G)} * (x6 * x12)));",
            f"    const float b23_2 = fmaf({lit(T_B)}, x4 * x9, fmaf(-{lit(T_A)}, x4 * x11, fmaf({lit(T_D)}, x5 * x10, fmaf({lit(T_E)}, x6 * x13, fmaf(-{lit(T_C)}, x7 * x12, fmaf({lit(T_D)}, x7 * x14, fmaf(-{lit(T_A)}, x8 * x13, {lit(T_B)} * (x8 * x15))))))));",
        ] + _emit_M_v("h0", "h1", "h2", "h3", "h4", "x1", "x2", "x3", "mhx1_") + _emit_T_q("h", "th_") + [
            "    dx0 = fmaf(w19, fmaf(g1, b12_0, fmaf(g2, b12_1, g3 * b12_2)), fmaf(w26, fmaf(g1, b23_0, fmaf(g2, b23_1, g3 * b23_2)), dx0));",
            f"    const float v4344_0 = {lit(S53)} * fmaf(w43, b12_0, w44 * b23_0);",
            f"    const float v4344_1 = {lit(S53)} * fmaf(w43, b12_1, w44 * b23_1);",
            f"    const float v4344_2 = {lit(S53)} * fmaf(w43, b12_2, w44 * b23_2);",
        ] + _emit_M_v("h0", "h1", "h2", "h3", "h4", "v4344_0", "v4344_1", "v4344_2", "dx1_43_") + [
            "    dx1 += dx1_43_0; dx2 += dx1_43_1; dx3 += dx1_43_2;",
            f"    const float v4546_0 = {lit(S53)} * fmaf(w45, b12_0, w46 * b23_0);",
            f"    const float v4546_1 = {lit(S53)} * fmaf(w45, b12_1, w46 * b23_1);",
            f"    const float v4546_2 = {lit(S53)} * fmaf(w45, b12_2, w46 * b23_2);",
        ] + _emit_dT_dx3("v4546_0", "v4546_1", "v4546_2", "h") + _emit_M_v("x4", "x5", "x6", "x7", "x8", "g1", "g2", "g3", "m2g_") + [
            "    const float w19_23 = fmaf(w19, x0, w23);",
            "    const float w26_27 = fmaf(w26, x0, w27);",
            f"    const float c11 = (g0 * w11) * {lit(C1)};",
            "    dx1 = fmaf(c11, b23_0, dx1); dx2 = fmaf(c11, b23_1, dx2); dx3 = fmaf(c11, b23_2, dx3);",
            f"    const float u12_0 = fmaf(w19_23, g1, {lit(S53)} * fmaf(w43, mhx1_0, w45 * th_0));",
            f"    const float u12_1 = fmaf(w19_23, g2, {lit(S53)} * fmaf(w43, mhx1_1, w45 * th_1));",
            f"    const float u12_2 = fmaf(w19_23, g3, {lit(S53)} * fmaf(w43, mhx1_2, w45 * th_2));",
        ] + _emit_M_v("x4", "x5", "x6", "x7", "x8", "u12_0", "u12_1", "u12_2", "m2u12_") + [
            "    dx1 += m2u12_0; dx2 += m2u12_1; dx3 += m2u12_2;",
            f"    dx4 = fmaf({lit(MB)}, fmaf(u12_0, x3, fmaf(u12_2, x1, w28 * fmaf(g1, b23_2, g3 * b23_0))), dx4);",
            f"    dx5 = fmaf({lit(MB)}, fmaf(u12_0, x2, fmaf(u12_1, x1, w28 * fmaf(g1, b23_1, g2 * b23_0))), dx5);",
            f"    dx6 = fmaf({lit(MA)}, fmaf(2.0f * u12_1, x2, fmaf(-u12_0, x1, fmaf(-u12_2, x3, w28 * fmaf(2.0f * g2, b23_1, -fmaf(g1, b23_0, g3 * b23_2))))), dx6);",
            f"    dx7 = fmaf({lit(MB)}, fmaf(u12_1, x3, fmaf(u12_2, x2, w28 * fmaf(g2, b23_2, g3 * b23_1))), dx7);",
            f"    dx8 = fmaf({lit(MB)}, fmaf(u12_2, x3, fmaf(-u12_0, x1, w28 * fmaf(g3, b23_2, -g1 * b23_0))), dx8);",
            f"    const float u23_0 = fmaf(w28, m2g_0, fmaf(w26_27, g1, fmaf(c11, x1, {lit(S53)} * fmaf(w44, mhx1_0, w46 * th_0))));",
            f"    const float u23_1 = fmaf(w28, m2g_1, fmaf(w26_27, g2, fmaf(c11, x2, {lit(S53)} * fmaf(w44, mhx1_1, w46 * th_1))));",
            f"    const float u23_2 = fmaf(w28, m2g_2, fmaf(w26_27, g3, fmaf(c11, x3, {lit(S53)} * fmaf(w44, mhx1_2, w46 * th_2))));",
        ] + _emit_Tt_v("u23_0", "u23_1", "u23_2", "tu23_") + [
            "    dx4 += tu23_0; dx5 += tu23_1; dx6 += tu23_2; dx7 += tu23_3; dx8 += tu23_4;",
            f"    dx9  = fmaf({lit(T_B)}, fmaf(u23_0, x8, u23_2 * x4), dx9);",
            f"    dx10 = fmaf({lit(T_D)}, fmaf(u23_0, x7, fmaf(u23_1, x4, u23_2 * x5)), dx10);",
            f"    dx11 = fmaf({lit(T_A)}, fmaf(u23_0, x8, -u23_2 * x4), fmaf({lit(T_E)}, u23_0 * x6, fmaf({lit(T_F)}, u23_1 * x5, dx11)));",
            f"    dx12 = fmaf(-{lit(T_C)}, fmaf(u23_0, x5, u23_2 * x7), fmaf({lit(T_G)}, u23_1 * x6, dx12));",
            f"    dx13 = fmaf(-{lit(T_A)}, fmaf(u23_0, x4, u23_2 * x8), fmaf({lit(T_E)}, u23_2 * x6, fmaf({lit(T_F)}, u23_1 * x7, dx13)));",
            f"    dx14 = fmaf({lit(T_D)}, fmaf(-u23_0, x5, fmaf(u23_1, x8, u23_2 * x7)), dx14);",
            f"    dx15 = fmaf({lit(T_B)}, fmaf(-u23_0, x4, u23_2 * x8), dx15);",
            "  }",
            "  {",
            f"    const float qhx_0 = fmaf({lit(0.5*Q22_B)}, fmaf(h1, x7, h3 * x5), -{lit(0.5*Q22_A)} * fmaf(h0, x6, h2 * x4));",
            f"    const float qhx_1 = fmaf({lit(0.5*Q22_B)}, fmaf(h0, x7, fmaf(h3, x4, -fmaf(h1, x8, h4 * x5))), {lit(0.5*Q22_C)} * fmaf(h1, x6, h2 * x5));",
            f"    const float qhx_2 = fmaf({lit(Q22_C)}, fmaf(h2, x6, -fmaf(h0, x4, h4 * x8)), {lit(Q22_D)} * fmaf(h1, x5, h3 * x7));",
            f"    const float qhx_3 = fmaf({lit(0.5*Q22_B)}, fmaf(h0, x5, fmaf(h1, x4, fmaf(h3, x8, h4 * x7))), {lit(0.5*Q22_C)} * fmaf(h2, x7, h3 * x6));",
            f"    const float qhx_4 = fmaf({lit(Q22_E)}, fmaf(h3, x7, -h1 * x5), -{lit(0.5*Q22_A)} * fmaf(h2, x8, h4 * x6));",
            "    {",
            "      const float w32 = __ldg(wr + 32 * C), w40 = __ldg(wr + 40 * C), w47 = __ldg(wr + 47 * C);",
            f"      const float c32_40 = {lit(S53)} * fmaf(w40, x0, w32);",
            f"      const float c47 = {lit(S53)} * w47;",
        ] + _emit_Tt_v("x1", "x2", "x3", "q13_", "      ") + [
            f"      dx0 = fmaf(w40 * {lit(S53)}, fmaf(h0, q13_0, fmaf(h1, q13_1, fmaf(h2, q13_2, fmaf(h3, q13_3, h4 * q13_4)))), dx0);",
            "      const float dq13_0 = fmaf(c32_40, h0, c47 * qhx_0);",
            "      const float dq13_1 = fmaf(c32_40, h1, c47 * qhx_1);",
            "      const float dq13_2 = fmaf(c32_40, h2, c47 * qhx_2);",
            "      const float dq13_3 = fmaf(c32_40, h3, c47 * qhx_3);",
            "      const float dq13_4 = fmaf(c32_40, h4, c47 * qhx_4);",
        ] + _emit_T_q("dq13_", "t_dq13_", "      ") + [
            "      dx1 += t_dq13_0; dx2 += t_dq13_1; dx3 += t_dq13_2;",
        ] + _emit_dT_dx3("x1", "x2", "x3", "dq13_", "      ") + _emit_Q22_bilin("h", "q13_", "dx2_47_", "      ") + [
            "      dx4 = fmaf(c47, dx2_47_0, dx4); dx5 = fmaf(c47, dx2_47_1, dx5); dx6 = fmaf(c47, dx2_47_2, dx6);",
            "      dx7 = fmaf(c47, dx2_47_3, dx7); dx8 = fmaf(c47, dx2_47_4, dx8);",
            "    }",
        ] + _emit_Tt_v("g1", "g2", "g3", "g13_", "    ") + [
            "    float dg13_0 = 0.0f, dg13_1 = 0.0f, dg13_2 = 0.0f, dg13_3 = 0.0f, dg13_4 = 0.0f;",
            "    {",
            f"      const float a9 = (g0 * __ldg(wr + 9 * C)) * {lit(C2)};",
            "      const float w20 = __ldg(wr + 20 * C), w31 = __ldg(wr + 31 * C), w39 = __ldg(wr + 39 * C);",
            "      const float w31_39 = fmaf(w39, x0, w31);",
            f"      const float q0 = {lit(S2)} * (x1 * x3);",
            f"      const float q1 = {lit(S2)} * (x1 * x2);",
            f"      const float q2 = fmaf({lit(C11_B)}, x2 * x2, -{lit(C11_A)} * fmaf(x1, x1, x3 * x3));",
            f"      const float q3 = {lit(S2)} * (x2 * x3);",
            f"      const float q4 = {lit(S2H)} * fmaf(x3, x3, -x1 * x1);",
            "      dx0 = fmaf(w39, fmaf(h0, q0, fmaf(h1, q1, fmaf(h2, q2, fmaf(h3, q3, h4 * q4)))), dx0);",
            "      dx4 = fmaf(a9, q0, dx4); dx5 = fmaf(a9, q1, dx5); dx6 = fmaf(a9, q2, dx6); dx7 = fmaf(a9, q3, dx7); dx8 = fmaf(a9, q4, dx8);",
            "      dg13_0 = fmaf(w20, q0, dg13_0); dg13_1 = fmaf(w20, q1, dg13_1); dg13_2 = fmaf(w20, q2, dg13_2); dg13_3 = fmaf(w20, q3, dg13_3); dg13_4 = fmaf(w20, q4, dg13_4);",
            "      const float dq0 = fmaf(a9, x4, fmaf(w20, g13_0, w31_39 * h0));",
            "      const float dq1 = fmaf(a9, x5, fmaf(w20, g13_1, w31_39 * h1));",
            "      const float dq2 = fmaf(a9, x6, fmaf(w20, g13_2, w31_39 * h2));",
            "      const float dq3 = fmaf(a9, x7, fmaf(w20, g13_3, w31_39 * h3));",
            "      const float dq4 = fmaf(a9, x8, fmaf(w20, g13_4, w31_39 * h4));",
            f"      dx1 = fmaf({lit(S2)}, fmaf(dq0, x3, fmaf(dq1, x2, -dq4 * x1)), fmaf(-{lit(2.0 * C11_A)}, dq2 * x1, dx1));",
            f"      dx2 = fmaf({lit(S2)}, fmaf(dq1, x1, dq3 * x3), fmaf({lit(2.0 * C11_B)}, dq2 * x2, dx2));",
            f"      dx3 = fmaf({lit(S2)}, fmaf(dq0, x1, fmaf(dq3, x2, dq4 * x3)), fmaf(-{lit(2.0 * C11_A)}, dq2 * x3, dx3));",
            "    }",
            "    {",
            f"      const float a10 = (g0 * __ldg(wr + 10 * C)) * {lit(C2)};",
            "      const float w21 = __ldg(wr + 21 * C), w24 = __ldg(wr + 24 * C);",
            "      const float w33 = __ldg(wr + 33 * C), w41 = __ldg(wr + 41 * C);",
            "      const float w33_41 = fmaf(w41, x0, w33);",
            f"      const float q0 = fmaf({lit(Q22_B)}, x5 * x7, -{lit(Q22_A)} * (x4 * x6));",
            f"      const float q1 = fmaf({lit(Q22_B)}, fmaf(x4, x7, -x5 * x8), {lit(Q22_C)} * (x5 * x6));",
            f"      const float q2 = fmaf({lit(Q22_C)}, fmaf(x6, x6, -fmaf(x4, x4, x8 * x8)), {lit(Q22_D)} * fmaf(x5, x5, x7 * x7));",
            f"      const float q3 = fmaf({lit(Q22_B)}, fmaf(x4, x5, x7 * x8), {lit(Q22_C)} * (x6 * x7));",
            f"      const float q4 = fmaf({lit(Q22_E)}, fmaf(x7, x7, -x5 * x5), -{lit(Q22_A)} * (x6 * x8));",
            "      dx0 = fmaf(w41, fmaf(h0, q0, fmaf(h1, q1, fmaf(h2, q2, fmaf(h3, q3, h4 * q4)))), dx0);",
            "      dx4 = fmaf(a10, q0, dx4); dx5 = fmaf(a10, q1, dx5); dx6 = fmaf(a10, q2, dx6); dx7 = fmaf(a10, q3, dx7); dx8 = fmaf(a10, q4, dx8);",
            f"      dx1 = fmaf(w21, fmaf({lit(MB)}, fmaf(q0, g3, fmaf(q1, g2, -q4 * g1)), -{lit(MA)} * (q2 * g1)), dx1);",
            f"      dx2 = fmaf(w21, fmaf({lit(MB)}, fmaf(q1, g1, q3 * g3), {lit(2.0 * MA)} * (q2 * g2)), dx2);",
            f"      dx3 = fmaf(w21, fmaf({lit(MB)}, fmaf(q0, g1, fmaf(q3, g2, q4 * g3)), -{lit(MA)} * (q2 * g3)), dx3);",
            "      dg13_0 = fmaf(w24, q0, dg13_0); dg13_1 = fmaf(w24, q1, dg13_1); dg13_2 = fmaf(w24, q2, dg13_2); dg13_3 = fmaf(w24, q3, dg13_3); dg13_4 = fmaf(w24, q4, dg13_4);",
            f"      const float dq0 = fmaf(a10, x4, fmaf(w21 * {lit(MB)}, fmaf(g1, x3, g3 * x1), fmaf(w24, g13_0, w33_41 * h0)));",
            f"      const float dq1 = fmaf(a10, x5, fmaf(w21 * {lit(MB)}, fmaf(g1, x2, g2 * x1), fmaf(w24, g13_1, w33_41 * h1)));",
            f"      const float dq2 = fmaf(a10, x6, fmaf(w21 * {lit(MA)}, fmaf(2.0f * g2, x2, -fmaf(g1, x1, g3 * x3)), fmaf(w24, g13_2, w33_41 * h2)));",
            f"      const float dq3 = fmaf(a10, x7, fmaf(w21 * {lit(MB)}, fmaf(g2, x3, g3 * x2), fmaf(w24, g13_3, w33_41 * h3)));",
            f"      const float dq4 = fmaf(a10, x8, fmaf(w21 * {lit(MB)}, fmaf(g3, x3, -g1 * x1), fmaf(w24, g13_4, w33_41 * h4)));",
            f"      dx4 = fmaf(-{lit(Q22_A)}, fmaf(dq0, x6, dq2 * x4), fmaf({lit(Q22_B)}, fmaf(dq1, x7, dq3 * x5), dx4));",
            f"      dx5 = fmaf({lit(Q22_B)}, fmaf(dq0, x7, fmaf(dq3, x4, fmaf(-dq1, x8, -dq4 * x5))), fmaf({lit(Q22_C)}, fmaf(dq1, x6, dq2 * x5), dx5));",
            f"      dx6 = fmaf(-{lit(Q22_A)}, fmaf(dq0, x4, fmaf(dq4, x8, -dq2 * x6)), fmaf({lit(Q22_C)}, fmaf(dq1, x5, dq3 * x7), dx6));",
            f"      dx7 = fmaf({lit(Q22_B)}, fmaf(dq0, x5, fmaf(dq1, x4, fmaf(dq3, x8, dq4 * x7))), fmaf({lit(Q22_C)}, fmaf(dq2, x7, dq3 * x6), dx7));",
            f"      dx8 = fmaf(-{lit(Q22_A)}, fmaf(dq2, x8, dq4 * x6), fmaf({lit(Q22_B)}, fmaf(-dq1, x5, dq3 * x7), dx8));",
            "    }",
            "    float dq0, dq1, dq2, dq3, dq4;",
            "    {",
            f"      const float a12 = (g0 * __ldg(wr + 12 * C)) * {lit(C2)};",
            "      const float w22 = __ldg(wr + 22 * C), w25 = __ldg(wr + 25 * C);",
            "      const float w34 = __ldg(wr + 34 * C), w42 = __ldg(wr + 42 * C), w48 = __ldg(wr + 48 * C);",
            "      const float w34_42 = fmaf(w42, x0, w34);",
            f"      const float q0 = fmaf({lit(Q33_A)}, fmaf(x11, x15, -x9 * x13), fmaf(-{lit(Q33_B)}, x10 * x12, {lit(Q33_C)} * (x11 * x13)));",
            f"      const float q1 = fmaf({lit(Q33_D)}, fmaf(x9, x14, -x10 * x15), fmaf({lit(Q33_E)}, fmaf(x10, x13, -x11 * x14), {lit(Q33_F)} * (x11 * x12)));",
            f"      const float q2 = fmaf(-{lit(Q33_G)}, fmaf(x9, x9, x15 * x15), fmaf({lit(Q33_H)}, fmaf(x11, x11, x13 * x13), {lit(Q33_I)} * (x12 * x12)));",
            f"      const float q3 = fmaf({lit(Q33_D)}, fmaf(x9, x10, x14 * x15), fmaf({lit(Q33_E)}, fmaf(x10, x11, x13 * x14), {lit(Q33_F)} * (x12 * x13)));",
            f"      const float q4 = fmaf(-{lit(Q33_A)}, fmaf(x9, x11, x13 * x15), fmaf({lit(Q33_J)}, fmaf(x13, x13, -x11 * x11), -{lit(Q33_B)} * (x12 * x14)));",
            "      dx0 = fmaf(w42, fmaf(h0, q0, fmaf(h1, q1, fmaf(h2, q2, fmaf(h3, q3, h4 * q4)))), dx0);",
            _st(0, 0, "dx0"),
            f"      dx1 = fmaf(w22, fmaf({lit(MB)}, fmaf(q0, g3, fmaf(q1, g2, -q4 * g1)), -{lit(MA)} * (q2 * g1)), dx1);",
            f"      dx2 = fmaf(w22, fmaf({lit(MB)}, fmaf(q1, g1, q3 * g3), {lit(2.0 * MA)} * (q2 * g2)), dx2);",
            f"      dx3 = fmaf(w22, fmaf({lit(MB)}, fmaf(q0, g1, fmaf(q3, g2, q4 * g3)), -{lit(MA)} * (q2 * g3)), dx3);",
            _st(1, 0, "dx1"),
            _st(1, 1, "dx2"),
            _st(1, 2, "dx3"),
            "      dx4 = fmaf(a12, q0, dx4); dx5 = fmaf(a12, q1, dx5); dx6 = fmaf(a12, q2, dx6); dx7 = fmaf(a12, q3, dx7); dx8 = fmaf(a12, q4, dx8);",
        ] + _emit_Q22_bilin("h", "q", "dx2_48_", "      ") + [
            "      dx4 = fmaf(w48, dx2_48_0, dx4); dx5 = fmaf(w48, dx2_48_1, dx5); dx6 = fmaf(w48, dx2_48_2, dx6);",
            "      dx7 = fmaf(w48, dx2_48_3, dx7); dx8 = fmaf(w48, dx2_48_4, dx8);",
            _st(2, 0, "dx4"),
            _st(2, 1, "dx5"),
            _st(2, 2, "dx6"),
            _st(2, 3, "dx7"),
            _st(2, 4, "dx8"),
            "      dg13_0 = fmaf(w25, q0, dg13_0); dg13_1 = fmaf(w25, q1, dg13_1); dg13_2 = fmaf(w25, q2, dg13_2); dg13_3 = fmaf(w25, q3, dg13_3); dg13_4 = fmaf(w25, q4, dg13_4);",
            f"      dq0 = fmaf(a12, x4, fmaf(w22 * {lit(MB)}, fmaf(g1, x3, g3 * x1), fmaf(w25, g13_0, fmaf(w34_42, h0, w48 * qhx_0))));",
            f"      dq1 = fmaf(a12, x5, fmaf(w22 * {lit(MB)}, fmaf(g1, x2, g2 * x1), fmaf(w25, g13_1, fmaf(w34_42, h1, w48 * qhx_1))));",
            f"      dq2 = fmaf(a12, x6, fmaf(w22 * {lit(MA)}, fmaf(2.0f * g2, x2, -fmaf(g1, x1, g3 * x3)), fmaf(w25, g13_2, fmaf(w34_42, h2, w48 * qhx_2))));",
            f"      dq3 = fmaf(a12, x7, fmaf(w22 * {lit(MB)}, fmaf(g2, x3, g3 * x2), fmaf(w25, g13_3, fmaf(w34_42, h3, w48 * qhx_3))));",
            f"      dq4 = fmaf(a12, x8, fmaf(w22 * {lit(MB)}, fmaf(g3, x3, -g1 * x1), fmaf(w25, g13_4, fmaf(w34_42, h4, w48 * qhx_4))));",
            "    }",
            f"    dx9  = fmaf(-{lit(Q33_A)}, fmaf(dq0, x13, dq4 * x11), fmaf({lit(Q33_D)}, fmaf(dq1, x14, dq3 * x10), fmaf(-{lit(2.0 * Q33_G)}, dq2 * x9, dx9)));",
            f"    dx10 = fmaf(-{lit(Q33_B)}, dq0 * x12, fmaf({lit(Q33_D)}, fmaf(dq3, x9, -dq1 * x15), fmaf({lit(Q33_E)}, fmaf(dq1, x13, dq3 * x11), dx10)));",
            f"    dx11 = fmaf({lit(Q33_A)}, fmaf(dq0, x15, -dq4 * x9), fmaf({lit(Q33_C)}, fmaf(dq0, x13, -dq4 * x11), fmaf({lit(Q33_E)}, fmaf(dq3, x10, -dq1 * x14), fmaf({lit(Q33_F)}, dq1 * x12, fmaf({lit(2.0 * Q33_H)}, dq2 * x11, dx11)))));",
            f"    dx12 = fmaf(-{lit(Q33_B)}, fmaf(dq0, x10, dq4 * x14), fmaf({lit(Q33_F)}, fmaf(dq1, x11, dq3 * x13), fmaf({lit(2.0 * Q33_I)}, dq2 * x12, dx12)));",
            f"    dx13 = fmaf(-{lit(Q33_A)}, fmaf(dq0, x9, dq4 * x15), fmaf({lit(Q33_C)}, fmaf(dq0, x11, dq4 * x13), fmaf({lit(Q33_E)}, fmaf(dq1, x10, dq3 * x14), fmaf({lit(Q33_F)}, dq3 * x12, fmaf({lit(2.0 * Q33_H)}, dq2 * x13, dx13)))));",
            f"    dx14 = fmaf({lit(Q33_D)}, fmaf(dq1, x9, dq3 * x15), fmaf({lit(Q33_E)}, fmaf(dq3, x13, -dq1 * x11), fmaf(-{lit(Q33_B)}, dq4 * x12, dx14)));",
            f"    dx15 = fmaf({lit(Q33_A)}, fmaf(dq0, x11, -dq4 * x13), fmaf({lit(Q33_D)}, fmaf(dq3, x14, -dq1 * x10), fmaf(-{lit(2.0 * Q33_G)}, dq2 * x15, dx15)));",
        ] + _emit_dT_dx3("g1", "g2", "g3", "dg13_")
        for m_i in range(7):
            L.append(_st(3, m_i, f"dx{9 + m_i}", pfx="    "))
        L += [
            "  }",
            "  }",
            "  if (dD) {",
            "    #pragma unroll",
            "    for (int off = 16; off > 0; off >>= 1) dot += loup_shfl_xor32(dot, off);",
            "    if ((threadIdx.x & 31) == 0) atomicAdd(dD + a, -s * dot);",
            "  }",
            "}",
        ]
        return "\n".join(L)

    out_text = "\n".join(FS) + "\n\n" + _emit_bwd_so3_00dc(f"gprod_bwd_so3_{sig}", False) + "\n"
    if dm_half:
        out_text += "\n" + _emit_bwd_so3_00dc(f"gprod_bwd_h2_so3_{sig}", True) + "\n"
    return out_text
