"""The product kernels' CUDA source (JIT_DESIGN.md stage 3): one factored symmetric contraction (FastMACE's
sc_factored program) as gprod_fwd / bwd / fwdc / bwdc and, for lmax_out 0, the fused readouts gprod_ro1(s|c)_fused.

codegen/gen_generic.py compiles the products of the build's models into the library; loupmd/export/generic.py stores
the same source in each bundle, so a model outside that set is compiled at load by NVRTC (src/generic.cu). Importing
this module changes no environment variables (gen_generic.py hides the GPU; the exporter must not).
"""
from __future__ import annotations

from collections import defaultdict
import struct


# Verified terminal lmax_out=0 signatures eligible for Plan 1C lab fused readout variants
# (unit-seed gradient before SiLU barriers and gradient-first Euler product P = (t + 2 P1 + P2) / 3).
LAB_PRODUCT_SIGS = frozenset({"ae0a447b65f4fcd4"})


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
