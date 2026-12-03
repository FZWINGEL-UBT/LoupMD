"""``loupgym repair``: layer-0 radial-bias rows (nonzero after pre-0.0.5 fine-tunes) are found and zeroed."""
from __future__ import annotations

import numpy as np
import pytest

from loupgym.cli import main
from loupgym.finetune.repair import cutoff_bias, repair
from loupmd.errors import InputError
from loupmd.export.bundle import read_bundle, write_bundle

S, JP, NC, INTERVALS = 3, 5, 8, 4  # species, folded columns per species (bias last), message width, spline intervals


def _bundle(path, bias=0.0, column_at_rmax=1.0, first_hidden=1):
    rng = np.random.default_rng(0)
    tensors = {}
    for l in range(4):
        c0 = rng.standard_normal((S * JP, NC)).astype(np.float32)
        c0[[s * JP + JP - 1 for s in range(S)]] = bias
        tensors[f"L0.first_C0_{l}"] = c0
    spline = rng.standard_normal((1, INTERVALS, JP + 1, 4)).astype(np.float32)
    spline[:, :, JP - 1, :] = [column_at_rmax, 0.0, 0.0, 0.0]  # the constant column
    tensors["L0.spline"] = spline
    tensors["r_max"] = np.array([5.0])
    write_bundle(path, {"S": S, "n_layers": 1, "L0.first_hidden": first_hidden}, tensors)
    return path


def test_exported_bundle_has_no_step(tmp_path):
    r = cutoff_bias(_bundle(tmp_path / "base.loup"))
    assert r == {"bias_max": 0.0, "column_at_rmax": 1.0, "discontinuous": False}


def test_trained_bias_rows_are_a_step(tmp_path):
    r = cutoff_bias(_bundle(tmp_path / "ft.loup", bias=3e-4))
    assert r["discontinuous"] and r["bias_max"] == pytest.approx(3e-4)


def test_bias_column_that_vanishes_at_rmax_is_no_step(tmp_path):
    assert not cutoff_bias(_bundle(tmp_path / "ft.loup", bias=3e-4, column_at_rmax=0.0))["discontinuous"]


def test_no_folded_layer_zero_is_left_alone(tmp_path):
    src = _bundle(tmp_path / "ft.loup", bias=3e-4, first_hidden=0)
    assert not cutoff_bias(src)["discontinuous"]
    repair(src, tmp_path / "out.loup")
    assert (tmp_path / "out.loup").read_bytes() == src.read_bytes()


def test_repair_zeroes_only_the_bias_rows(tmp_path):
    src = _bundle(tmp_path / "ft.loup", bias=3e-4)
    out = repair(src, tmp_path / "fixed.loup")
    assert out["discontinuous"] and out["output"] == str(tmp_path / "fixed.loup")
    assert not cutoff_bias(tmp_path / "fixed.loup")["discontinuous"]
    meta_a, a = read_bundle(src)
    meta_b, b = read_bundle(tmp_path / "fixed.loup")
    assert meta_a == meta_b and a.keys() == b.keys()
    bias = [s * JP + JP - 1 for s in range(S)]
    for name in a:
        if name.startswith("L0.first_C0_"):
            assert np.all(b[name][bias] == 0.0)
            keep = np.ones(S * JP, bool)
            keep[bias] = False
            np.testing.assert_array_equal(a[name][keep], b[name][keep])
        else:
            np.testing.assert_array_equal(a[name], b[name])
    assert len(src.read_bytes()) == len((tmp_path / "fixed.loup").read_bytes())


def test_repair_refuses_to_overwrite_its_input(tmp_path):
    src = _bundle(tmp_path / "ft.loup", bias=3e-4)
    with pytest.raises(InputError):
        repair(src, src)


def test_cli_reports_and_repairs(tmp_path, capsys):
    src = _bundle(tmp_path / "ft.loup", bias=3e-4)
    assert main(["repair", str(src)]) == 0
    assert "energy steps at the cutoff" in capsys.readouterr().out
    assert not (tmp_path / "fixed.loup").exists()
    assert main(["repair", str(src), "-o", str(tmp_path / "fixed.loup")]) == 0
    assert "wrote" in capsys.readouterr().out
    assert not cutoff_bias(tmp_path / "fixed.loup")["discontinuous"]


def test_not_a_bundle(tmp_path):
    (tmp_path / "x.loup").write_bytes(b"nope")
    with pytest.raises(InputError):
        cutoff_bias(tmp_path / "x.loup")
    with pytest.raises(InputError):
        cutoff_bias(tmp_path / "missing.loup")
    assert main(["repair", str(tmp_path / "missing.loup")]) == 1
