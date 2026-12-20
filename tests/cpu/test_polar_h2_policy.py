"""Regression tests for MACE-POLAR-1 H2 default policy (Fix #1) and non-finite KE guard wiring (Fix #2).

Compiles a tiny host-only C++ harness against ``src/polar_h2_policy.hpp`` with ``g++`` (just like
``test_tile_plan.py``) so the exact C++ decision logic shared by ``src/polar.cu`` and ``src/generic.cu``
is tested on CPU without a GPU or ``libloupmd.so``.
"""
from __future__ import annotations

import ctypes
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
HEADER = ROOT / "src" / "polar_h2_policy.hpp"

HARNESS = r"""
#include "polar_h2_policy.hpp"

extern "C" {
int test_lr(const char* lr_env, const char* shared_env, int is_hip, int maj, int min, int max_lmax_x) {
    return loup::polar_h2_lr_enabled(lr_env, shared_env, is_hip != 0, maj, min, max_lmax_x) ? 1 : 0;
}
int test_bb(const char* bb_env, const char* shared_env, int is_hip, int maj, int min, int max_lmax_x) {
    return loup::polar_h2_bb_enabled(bb_env, shared_env, is_hip != 0, maj, min, max_lmax_x) ? 1 : 0;
}
}
"""


@pytest.fixture(scope="module")
def policy(tmp_path_factory):
    gxx = shutil.which("g++")
    if gxx is None or not HEADER.is_file():
        pytest.skip("needs g++ and the source tree")
    work = tmp_path_factory.mktemp("polar_h2_policy")
    src = work / "harness.cpp"
    out = work / "libpolarh2policy.so"
    src.write_text(HARNESS, encoding="utf-8")
    done = subprocess.run(
        [gxx, "-std=c++17", "-O2", "-shared", "-fPIC", f"-I{ROOT / 'src'}", str(src), "-o", str(out)],
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stderr[-3000:]
    lib = ctypes.CDLL(str(out))
    sig = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.test_lr.argtypes = sig
    lib.test_lr.restype = ctypes.c_int
    lib.test_bb.argtypes = sig
    lib.test_bb.restype = ctypes.c_int

    def enc(val):
        return None if val is None else val.encode("ascii")

    def lr(lr_env=None, shared_env=None, *, is_hip=False, cc=(8, 9), max_lmax_x=1):
        return bool(lib.test_lr(enc(lr_env), enc(shared_env), int(is_hip), cc[0], cc[1], max_lmax_x))

    def bb(bb_env=None, shared_env=None, *, is_hip=False, cc=(8, 9), max_lmax_x=1):
        return bool(lib.test_bb(enc(bb_env), enc(shared_env), int(is_hip), cc[0], cc[1], max_lmax_x))

    return lr, bb


@pytest.mark.parametrize("cc,want_lr,want_bb", [
    ((8, 0), True, True),
    ((8, 6), True, True),
    ((8, 9), True, True),
    ((9, 0), False, False),
    ((10, 0), False, False),
    ((12, 0), True, True),
])
@pytest.mark.parametrize("max_lmax_x", [0, 1, 2])
def test_polar_s_m_and_l_defaults_stay_enabled_on_supported_ccs(policy, cc, want_lr, want_bb, max_lmax_x):
    lr, bb = policy
    assert lr(cc=cc, max_lmax_x=max_lmax_x) is want_lr
    assert bb(cc=cc, max_lmax_x=max_lmax_x) is want_bb


@pytest.mark.parametrize("cc", [(8, 0), (8, 6), (8, 9), (9, 0), (10, 0), (12, 0)])
@pytest.mark.parametrize("max_lmax_x", [3, 4])
def test_polar_lmax_x_ge_3_defaults_off_for_both_lr_and_bb(policy, cc, max_lmax_x):
    """B2 (h2r_FP32X_jam) unlocks lmax_x <= 2 (POLAR-1-S/M/L); lmax_x >= 3 stays opt-in."""
    lr, bb = policy
    assert lr(cc=cc, max_lmax_x=max_lmax_x) is False
    assert bb(cc=cc, max_lmax_x=max_lmax_x) is False


def test_explicit_env_overrides_force_on_or_off_with_specific_precedence(policy):
    lr, bb = policy
    # Explicit LOUP_POLAR_H2_LR=1 or LOUP_POLAR_H2=1 forces LR/BB ON even for lmax_x >= 3 and on cc 9.0 / HIP.
    for cc in ((8, 0), (8, 6), (8, 9), (9, 0), (12, 0)):
        assert lr("1", None, cc=cc, max_lmax_x=3) is True
        assert lr(None, "1", cc=cc, max_lmax_x=3) is True
        assert bb("1", None, cc=cc, max_lmax_x=3) is True
        assert bb(None, "1", cc=cc, max_lmax_x=3) is True
    assert lr("1", None, is_hip=True, cc=(0, 0), max_lmax_x=3) is True
    assert lr(None, None, is_hip=True, cc=(12, 0), max_lmax_x=1) is False
    assert bb(None, None, is_hip=True, cc=(12, 0), max_lmax_x=1) is False

    # Specific env var overrides shared LOUP_POLAR_H2; invalid/empty specific value falls through to shared/default.
    assert lr("0", "1", cc=(8, 9), max_lmax_x=1) is False
    assert lr("1", "0", cc=(8, 9), max_lmax_x=3) is True
    assert bb("0", "1", cc=(8, 9), max_lmax_x=1) is False
    assert bb("1", "0", cc=(8, 9), max_lmax_x=3) is True
    assert lr("", "1", cc=(8, 9), max_lmax_x=3) is True
    assert lr("auto", "0", cc=(8, 9), max_lmax_x=1) is False
    assert lr("auto", None, cc=(8, 9), max_lmax_x=1) is True
    assert lr("auto", None, cc=(8, 9), max_lmax_x=2) is True
    assert lr("auto", None, cc=(8, 9), max_lmax_x=3) is False


def test_source_wires_polar_policy_and_unconditional_ke_and_wavefront_guards():
    """Verify the C++/CUDA sources call the shared policy and guard KE unconditionally."""
    polar_src = (ROOT / "src" / "polar.cu").read_text(encoding="utf-8")
    generic_src = (ROOT / "src" / "generic.cu").read_text(encoding="utf-8")
    engine_src = (ROOT / "src" / "engine.cu").read_text(encoding="utf-8")

    assert "polar_h2_lr_enabled(" in polar_src
    assert "polar_h2_bb_enabled(" in generic_src
    assert "lr_->load(b, S_, n_layers_, max_lmax_x)" in generic_src

    # Fix #2: in run_md_loop, the !std::isfinite(ke) guard runs BEFORE `if (out_stats)`.
    m_run = re.search(
        r"if \(!std::isfinite\(ke\)\) \{.*?non-finite velocities after the MD block.*?\}.*?if \(out_stats\)",
        engine_src,
        re.S,
    )
    assert m_run is not None, "run_md_loop must guard !std::isfinite(ke) unconditionally before if (out_stats)"

    # Fix #2: in tiled_run_impl, !std::isfinite(e_kin) guards tiled MD unconditionally before `if (out_stats)`.
    m_tiled = re.search(
        r"if \(kinetic\(&e_kin\) != 0\) return -1;.*?if \(!std::isfinite\(e_kin\)\) \{.*?non-finite velocities after the tiled MD block.*?\}.*?if \(out_stats\)",
        engine_src,
        re.S,
    )
    assert m_tiled is not None, "tiled_run_impl must guard !std::isfinite(e_kin) unconditionally before if (out_stats)"

    # Fix #3: no raw `plan.grid[0] >= 12` wavefront gates remain in src/engine.cu.
    assert "plan.grid[0] >= 12" not in engine_src
    assert engine_src.count("loup::wavefront_eligible(") >= 3
