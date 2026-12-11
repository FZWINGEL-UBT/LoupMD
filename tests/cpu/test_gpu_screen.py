"""tools/dev/gpu_screen.py: the configurations a GPU's screen runs for MACE-POLAR-1."""
from tools.dev import gpu_screen as g

CCS = (120, 89, 86, 80, 90, 100)


def effective(cc, cfg):
    return {**g.defaults(cc, True), **cfg}


def test_the_base_of_a_long_range_case_is_the_engines_default():
    # each part on where polar.cu / generic.cu turn it on; never LOUP_POLAR_H2 itself; no W_2 halves on POLAR
    for cc in CCS:
        d = g.defaults(cc, True)
        assert "LOUP_POLAR_H2" not in d
        assert d["LOUP_POLAR_H2_LR"] == ("1" if cc in (120, 89, 86, 80) else "0")
        assert d["LOUP_POLAR_H2_BB"] == ("1" if cc in (120, 89, 86) else "0")
        assert d["LOUP_W2T_HALF"] == d["LOUP_W2F_HALF"] == "0"
        assert d["LOUP_POLAR_MESH_FP32"] == ("1" if cc in (120, 89, 86) else "0")


def test_every_polar_h2_combination_runs_once():
    for cc in CCS:
        seen = [(e["LOUP_POLAR_H2_LR"], e["LOUP_POLAR_H2_BB"]) for e in
                [effective(cc, {})] + [effective(cc, c) for n, c in g.flips(cc, True).items()
                                       if n.startswith("polar_h2") and "minm" not in n]]
        assert sorted(seen) == [("0", "0"), ("0", "1"), ("1", "0"), ("1", "1")], cc


def test_row_thresholds_only_where_a_part_is_on():
    for cc in CCS:
        f = g.flips(cc, True)
        d = g.defaults(cc, True)
        base_on = "1" in (d["LOUP_POLAR_H2_LR"], d["LOUP_POLAR_H2_BB"])
        assert ("polar_h2_minm=512" in f) == base_on
        assert f["polar_h2_both_minm=2048"] == {"LOUP_POLAR_H2_LR": "1", "LOUP_POLAR_H2_BB": "1",
                                                "LOUP_POLAR_H2_MINM": "2048"}


def test_short_range_cases_have_no_polar_switches():
    for cc in CCS:
        assert not any("POLAR" in k for c in g.flips(cc, False).values() for k in c)


def test_large_polar_cases_carry_fewer_steps():
    steps = {c[0]: (c[5] if len(c) > 5 else None) for c in g.CASES}
    assert steps["polar1m_nacl216"] is None
    assert steps["polar1m_nacl13824"] and steps["polar1m_nacl13824"] < 256
