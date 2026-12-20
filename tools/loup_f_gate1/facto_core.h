#pragma once
#include <cmath>

namespace loup_f::facto {
// Liu et al., arXiv:2611.03276, Eq. 13 & Table A1 specify a screened
// pair term with Rrep=6 A but not the constants. Use fixed ZBL with the
// MatGL NuclearRepulsion constants and p=3 polynomial (materialyzeai/matgl
// 12de876b2a4a557142bc07ffc9e9e95fe24d105b, layers/_zbl.py, utils/cutoff.py).
// Full pair, positive r in A. Count half on each directed edge, including
// periodic self images; dr is dE/dr (eV/A), not the negative force.
template<class R>
#ifdef __CUDACC__
__host__ __device__
#endif
inline R repulsion(int zi,int zj,R r,R& dr) {
    if(r>=R(6)){dr=0;return 0;}
    using std::exp;
    using std::pow;
    constexpr R inv_a=R(1./(.8854*.5291772105638411));
    const R q=(pow(R(zi),R(.23))+pow(R(zj),R(.23)))*inv_a;
    const R t=q*r;
    const R a=R(.18175)*exp(R(-3.19980)*t),b=R(.50986)*exp(R(-.94229)*t);
    const R c=R(.28022)*exp(R(-.40290)*t),d=R(.02817)*exp(R(-.20162)*t);
    const R s=a+b+c+d;
    const R ds=-q*(R(3.19980)*a+R(.94229)*b+R(.40290)*c+R(.20162)*d);
    // 1 - 10x^3 + 15x^4 - 6x^5; retain the triple root in FP32.
    const R x=r/R(6),u=(R(6)-r)/R(6);
    const R f=u*u*u*(R(1)+x*(R(3)+R(6)*x)),df=R(-5)*x*x*u*u;
    const R scale=R(14.399645351950548)*R(zi*zj)/r;
    dr=scale*(ds*f+s*(df-f/r));
    return scale*s*f;
}
} // namespace loup_f::facto
