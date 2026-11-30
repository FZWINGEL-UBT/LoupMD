"""Fast-tier tools (plans/fast-tiers.md): load FastLR-SK students, make one-layer checkpoints and bundles, scale the
LR-SK energy of a bundle.

- ``load_student(pt, dtype, device)``: the PyTorch student of a checkpoint (``loupgym.distill.fast_lrsk``).
- ``to_one_layer(pt_in, pt_out)``: the L1 part of an LR-SK checkpoint as a one-layer ILMlip checkpoint (``lrsk=0``,
  ``n_msg=0``): energy ``sw * E_site + E_ZBL``. For a student trained with c0 = c1 = c2 = 0 and no ``pol_field``
  (and ``r_max2`` below every pair distance) this is the whole student; for a full student it is the fast part of an
  impulse-MTS split.
- ``scale_lr_bundle(loup_in, loup_out, m)``: the bundle with ``E = sw * (E_site + m * E_LR) + E_ZBL`` (the pair term's
  ``energy_scale`` and ``lrsk_pol_u`` times m; ``u_Z`` and ``pol_u`` carry the energy scale already, and the engine
  uses ``energy_scale`` only for the pair term).
- ``site_only(model)``: the PyTorch student with ``E_LR = 0`` (``W_lr_rad`` and ``pol_u`` zeroed).

usage: python ftools.py one_layer IN.pt OUT.pt OUT.loup | scale IN.loup OUT.loup M
"""
from __future__ import annotations

import inspect
import sys
from pathlib import Path

import numpy as np

LR_KEYS = ("W_lr_rad", "W_qA", "b_qA", "W_qB", "b_qB", "W_p1A", "W_p1B", "W_g1A", "b_g1A", "W_g1B", "b_g1B",
           "W_p2A", "W_p2B", "W_g2A", "b_g2A", "W_g2B", "b_g2B", "pol_W0.weight", "pol_W0.bias", "pol_u",
           "std_b1", "std_b2", "rev_pair_idx", "lr_sym_mask", "bo_Wx", "bo_Wr", "bo_b", "bo_v",
           "pair_to_upair", "pair_to_sgn")


def _args(ck):
    a, sd = dict(ck["args"]), ck["state_dict"]
    if "zs" not in a:
        zz = sd["zz_pair"].cpu().numpy()
        S = int(round(np.sqrt(zz.size)))
        a["zs"] = [int(round(np.sqrt(float(zz[i * S + i])))) for i in range(S)]
    if isinstance(a.get("taper"), str):
        a["taper"] = [int(x) for x in a["taper"].split(",")]
    a["energy_scale"] = float(ck.get("energy_scale", a.get("energy_scale", 1.0)))
    a.setdefault("film_radials", "C1_R" in sd)
    a.setdefault("pol_field", "pol_W0.weight" in sd)
    if not isinstance(a.get("rs_pair"), dict):
        a.pop("rs_pair", None)  # the trainer's text form; the state dict's rs_pair buffer holds the radii
    return a, sd


def load_student(pt, dtype=None, device="cpu"):
    import torch
    from loupgym.distill.fast_lrsk import FastLRSKStudent
    dtype = dtype or torch.float64
    ck = torch.load(str(pt), map_location="cpu", weights_only=False)
    a, sd = _args(ck)
    sig = inspect.signature(FastLRSKStudent.__init__).parameters
    one_layer = not bool(a.get("lrsk", True)) and "W_lr_rad" not in sd
    old = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        m = FastLRSKStudent(**{k: v for k, v in a.items() if k in sig})
        if one_layer:  # a one-layer checkpoint: the model's lone pair term stays at zero
            missing, unexpected = m.load_state_dict(sd, strict=False)
            if unexpected or any(k not in ("W_lr_rad", "rev_pair_idx", "lr_sym_mask") for k in missing):
                raise KeyError(f"one-layer checkpoint {pt}: missing {missing}, unexpected {unexpected}")
            with torch.no_grad():
                m.W_lr_rad.zero_()
        else:
            m.load_state_dict(sd, strict=True)
        m = m.to(dtype=dtype)
        m.e0 = m.e0.double()
    finally:
        torch.set_default_dtype(old)
    return m.to(device).eval()


def site_only(model):
    import torch
    with torch.no_grad():
        model.W_lr_rad.zero_()
        if getattr(model, "pol_field", False):
            model.pol_u.zero_()
    return model


def to_one_layer(pt_in, pt_out, loup_out=None):
    import torch
    ck = torch.load(str(pt_in), map_location="cpu", weights_only=False)
    a, sd = _args(ck)
    sd1 = {k: v for k, v in sd.items() if k not in LR_KEYS}
    a1 = dict(a)
    a1.update(lrsk=False, n_msg=0, lmsg=0, r_gram=0, r_bisp=0, c0=0, c1=0, c2=0, pol_field=False, pol_gram=False,
              sw_mp=False, mp_cap=0.0, ef_cap=0.0, pair_mlp_width=0, decoupled_l2=False, remove_backflow=False,
              r_max2=float(a["r_max"]), n_base2=int(a["n_base"]), lfeat2=None, lout2=None,
              one_layer_from=str(Path(pt_in).name))
    out = {"state_dict": sd1, "energy_scale": a["energy_scale"], "args": a1}
    Path(pt_out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, str(pt_out))
    if loup_out is not None:
        from loupmd.export.ilmlip import export_ilmlip_checkpoint
        export_ilmlip_checkpoint(str(pt_out), str(loup_out))
    return pt_out


def scale_lr_bundle(loup_in, loup_out, m):
    from loupmd.export.bundle import read_bundle, write_bundle
    meta, t = read_bundle(loup_in)
    if int(meta.get("lrsk", "0")) != 1:
        raise ValueError(f"{loup_in}: not an LR-SK bundle")
    t = {k: np.array(v, copy=True) for k, v in t.items()}
    t["scalars"][4] *= float(m)
    if "lrsk_pol_u" in t:
        t["lrsk_pol_u"] = (t["lrsk_pol_u"].astype(np.float64) * float(m)).astype(np.float32)
    if "lrsk_bo_v" in t:
        raise ValueError("pair-MLP bundles are not handled")
    write_bundle(loup_out, meta, t)  # meta values are the original text
    return loup_out


def main():
    cmd = sys.argv[1]
    if cmd == "one_layer":
        to_one_layer(sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else None)
    elif cmd == "scale":
        scale_lr_bundle(sys.argv[2], sys.argv[3], float(sys.argv[4]))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
