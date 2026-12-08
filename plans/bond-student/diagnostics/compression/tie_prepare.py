"""Build a research trainer for four radial functions shared across H/O and l."""
from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[4]
repo = ROOT
lab = Path(os.environ.get("LOUPT_RADIAL_WORK",ROOT/".tmp_o/design_rank4"))
lab.mkdir(parents=True,exist_ok=True)
src = (repo/"src/train/loupt/loupt.cu").read_text(encoding="utf-8")
before_class = "template <typename T>\nstruct Model {"
before_step = "        step += 1;\n        for (int si : masked)"
assert src.count(before_class) == src.count(before_step) == 1
# Adam has one set of moments per weight. The four copies have the same initial
# parameter, and supplying identical gradients preserves equality at every step.
kernel = r"""
template <typename T>
__global__ void tie_water_basis_gradient(T* gradient) {
    const int k = threadIdx.x;
    T total = 0;
    for (int p = 0; p < 4; ++p) total += gradient[32*p + k];
    for (int p = 0; p < 4; ++p) gradient[32*p+k] = total * T(0.25);
}
"""
hook = """        step += 1;
        if (o.rr == 4 && o.nb == 8 && S == 2 && D.Fc == 2) {
            tie_water_basis_gradient<T><<<1, 32, 0, st>>>(g.p + slots[iWr].off);
            CK(cudaGetLastError());
        }
        for (int si : masked)"""
out = src.replace(before_class,kernel + "\n" + before_class).replace(before_step,hook)
(lab/"tied.cu").write_text(out, encoding="utf-8", newline="\n")
