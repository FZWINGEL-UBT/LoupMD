#pragma once
#include <stdexcept>
// ============================================================================
// loup_f_model.cuh — Loup-F v2 Pure-CUDA Conservative MLIP Model & Exact
// Reverse-over-Forward Training Engine (Templated Real = float|double).
//
// Features:
//   - Full periodic table (S <= 89), multi-head linear energy readouts,
//     universal C^2 ZBL baseline, periodic + non-periodic (pbc=0 0 0).
//   - Stage 1: S1-A / S1-B / S1-C x RegA / RegB-PairGate / RegB-Fact,
//     per-Z lmax(Z) in {2,3,4} with exact Newton-III symmetric masking,
//     nu2 Gram + nu3 7-triple Gaunt invariants, shared MLP trunk + per-element
//     expert residual branch.
//   - Stage 2: Reciprocal B2-P8 (20) / B2-P14+ (36) / B2-P16 (62) T_m couplings
//     matching tools/loup_f_gate0/gate0a/b2p14_math.cuh, equivariant packet
//     emitter (linear-path vectors & quadrupole), FP32 site switch (none /
//     prod / arith), optional collective scalar response (0.5*w*chi*phi^2),
//     and optional 2-body pair tail.
//   - Single-source templated <Num = Real | Dual<Real>> forward + backward
//     kernels for exact E/F/Virial AND exact parameter gradients dL/dtheta!
//   - Binary .loupf checkpoint save/load + Gate 0A FP16-LUT export helper.
//
// References:
//   - Loup_Foundation_Pareto.md §2-§7
//   - tools/loup_f_gate0/gate0a/b2p14_math.cuh & b2p14_kernels.cuh
//   - tools/loup_f_gate0/gate0b/s1_sh4.cuh
// ============================================================================

#include <cstdlib>
#include "common/extxyz_dataset.hpp"
#include "common/loup_f_dual.cuh"
#include "common/loup_f_soap.cuh"
#include "f4_base.cuh"
#include "../loup_f_gate0/gate0a/b2p14_math.cuh"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace loup_f_g1 {

static constexpr int G1_MAX_SP      = 89;
static constexpr int G1_MAX_HEADS   = 16;
static constexpr int G1_N_BASIS1    = 16;
static constexpr int G1_RANK_FACT   = 2;
// Spend extra capacity on independent equivariant densities, not extra
// scalar polynomials of the same densities (cf. arXiv:2611.11544).
template<int S,int V,int Q,int O,int H> struct MomentLayout {
    static constexpr int s1_regime=1, CG=1, R0=S, R1=V, R2=Q, R3=O, R4=H;
    static constexpr int RTOT=S+V+Q+O+H, OFF1=S, OFF2=S+3*V, OFF3=OFF2+5*Q;
    static constexpr int OFF4=OFF3+7*O, M1=OFF4+9*H;
};
using EdgeS1B=MomentLayout<6,5,4,3,2>;
using EdgeS1D=MomentLayout<10,6,6,4,2>;
using EdgeS1E=MomentLayout<7,6,5,4,2>;
using EdgeS1F=MomentLayout<10,8,8,4,2>;
static constexpr int G1_MAX_RTOT    = EdgeS1F::RTOT;
static constexpr int G1_VQ_STRIDE   = EdgeS1F::R1;

// V38: in each of l=1 and l=2 use both four-copy Gram blocks and
// one bridge between their anchors. The preceding 8x8 learned change
// of basis can mix all copies. Keep the W1 input width equal to S1-D.
__host__ __device__ constexpr bool gram_pair(int n,int a,int b) {
    return n!=8 || (a%2)==(b%2) || (a==0 && b==1);
}
constexpr int gram_width(int n) { return n==8 ? 2*10+1 : n*(n+1)/2; }
static constexpr int G1_MAX_CG      = 2;
static constexpr int G1_MAX_IN1     = 80;
static constexpr int SITE_JOINT_PARAMS = 4+12*80;
static constexpr int G1_MAX_GAUNT   = 256;

static constexpr int SW_NONE  = 0;
static constexpr int SW_PROD  = 1;
static constexpr int SW_ARITH = 2;

// ============================================================================
// 1. Model Configuration & Flat Parameter Offset Layout
// ============================================================================
struct LoupFParamOff {
    int W_rad1   = 0; // RegA: [n_pairs * RTOT * G1_NB]
    int W_basis1 = 0; // RegB: [16 * radial_width()]
    int M_mix1   = 0; // RegB: [RTOT * 16]
    int G_pair1  = 0; // RegB-Gate: [n_pairs * 16]
    int psi1     = 0; // RegB-Fact: [S * 2 * 16]
    int ez       = 0; // [S * CG]
    int Pv1      = 0; // [S * (R1*CG) * K1]
    int Pq1      = 0; // [S * (R2*CG) * K2]
    int Po1      = 0; // [S * (R3*CG) * K3]
    int Ph1      = 0; // [S * (R4*CG) * K4]
    int W1       = 0; // shared + private suffix, or paired [2,D_in1,64] in V6
    int b1       = 0; // [S * H1]
    int W_exp    = 0; // [S * H1 * H_exp]
    int b_exp    = 0; // [S * H_exp]
    int u_exp    = 0; // [S * H_exp]
    int u_head   = 0; // [n_heads * S * H1]
    // Stage 2 packet emitter & switch
    int W_xs     = 0; // [S * (H1 + R0*CG) * n0]
    int b_xs     = 0; // [S * n0]
    int W_xv     = 0; // [S * 2 * K1]
    int W_gv     = 0; // [S * H1 * 2 * gate_copies()]
    int W_xq     = 0; // [S * K2] (if has_q)
    int W_gq     = 0; // [S * H1 * gate_copies()] (if has_q)
    int W_sw     = 0; // [S * H1] (if sw_mode > 0)
    int b_sw     = 0; // [S]      (if sw_mode > 0)
    // Stage 2 reciprocal interaction
    int theta_tm = 0; // [n_tm] (20 / 36 / 38 axial / 62)
    int W_rad2   = 0; // RegA: [n_pairs * 4 * G1_NB]
    int W_basis2 = 0; // RegB: [filters2() * G1_NB]
    int G_pair2  = 0; // RegB-Gate: [n_pairs * filters2()]
    int psi2     = 0; // RegB-Fact: [S * 2 * 4]
    // Optional collective scalar response
    int chi      = 0; // [S]
    int W_coll   = 0; // [n_pairs * G1_NB] (RegA) or [G1_NB] (RegB)
    int G_coll   = 0; // RegB-Gate: [n_pairs] or RegB-Fact: [S * 2]
    // Optional 2-body pair tail
    int W_tail   = 0; // [n_pairs * tail_k]
    int total    = 0;
};

struct LoupFConfig {
    int S = 3;
    int n_heads = 1;
    int sp_z[G1_MAX_SP] = {};
    int sp_lmax[G1_MAX_SP] = {};

    int s1_kind   = 0; // 0=S1-A, 1=S1-B, 2=S1-C, 3=S1-D, 4=S1-E, 5=S1-F
    int s1_regime = 0; // 0=RegA, 1=RegB-PairGate, 2=RegB-Fact
    int p_dim     = 14; // 0=S1-only, 8, 14, 16
    int sw_mode   = SW_ARITH; // 0=none, 1=prod, 2=arith
    int coll_on   = 0;
    int tail_k    = 0; // 0..G1_NB
    int basis_r2  = 1;
    int zbl_on    = 1; // 0=off, 1=legacy switch (V3), 2=shifted core (V4)

    double rc1     = 4.2;
    double rc2     = 5.2;
    double rc_tail = 5.5;
    double warp1   = 0.0;
    double warp2   = 0.0;
    double scale   = 1.0;

    int k2        = 4;  // nu2 projection width cap
    int H1        = 64;
    int H_exp     = 16;
    int freeze_s1 = 0;  // 1 = freeze Stage-1 weights during Stage-B transfer

    // Derived dimensions
    int CG = 1;
    int R0 = 8, R1 = 6, R2 = 4, R3 = 4, R4 = 2, RTOT = 24, M1 = 92;
    int OFF1 = 8, OFF2 = 26, OFF3 = 46, OFF4 = 74;
    int K1 = 4, K2 = 4, K3 = 4, K4 = 2;
    int D_in1 = 0;
    int n0 = 3, has_q = 1, n_tm = 36;
    int n_pairs = 6;

    // Input standardization stats
    double mu1[G1_MAX_IN1] = {};
    double istd1[G1_MAX_IN1] = {};

    LoupFParamOff off;

    // V5 extends the old on-disk prefix, including its trailing alignment.
    alignas(double) int private_width = 0;

    // V6: 8 pairs of 8-column blocks. Bit b selects which copy of
    // logical lanes 8b..8b+7 feeds this central element. 0 is the common path.
    alignas(double) int overlap_bank = 0;
    uint8_t route[G1_MAX_SP] = {};

    // V7 uses previously unused radial channels in the cubic invariants.
    alignas(double) int extra_gaunt = 0;
    bool valid_extra_gaunt() const {
        return extra_gaunt == 1 && s1_kind == 1 && k2 >= 5 && k2 <= 6 &&
               !private_width && !overlap_bank;
    }

    // V8 keeps the complete V7 prefix. V8 modes are separate experiments,
    // not new defaults or alternate routes through a private expert bank.
    alignas(double) int pair_context = 0;
    // Modes 6/7 reuse the V9 tag, not the pair model's parameter layout.
    // Recompute the offsets from the mode before interpreting any payload.
    alignas(double) int message_pass = 0;
    // V10 refines the projected vector and quadrupole of four channels at
    // each center. Keep the V9 prefix byte-identical for old checkpoints.
    alignas(double) int refine = 0;
    alignas(double) int ordered = 0;
    alignas(double) int chemical_mix = 0;
    alignas(double) int cutoff_order = 2;
    double invariant_compression = 0;
    // V21 acts on complete irreps before both contractions and emission.
    double tensor_norm = 0;
    alignas(double) int relay = 0; // V26: scalar (1) or polar (2) before the S1-D site
    alignas(double) int tensor_rank = 0; // V27: learned cross-radial tensor factors
    alignas(double) int shell_phase = 0; // V29: radial resolution; V32: pair support
    alignas(double) int site_rank = 0; // V30: element-specific Gram/Gaunt contractions
    alignas(double) int rotate_channels = 0; // V34: scalar-conditioned orthogonal radial mixing
    alignas(double) int spline_knots = 0; // V35: cardinal cubic on S1 pair support
    alignas(double) int packet_gates = 0; // V36: gate each angular copy before P14 compression
    alignas(double) int spline_degree = 3; // V37: quintic interior, same C2 envelope
    alignas(double) int matrix_depth = 0; // V39: compact rank-0/1/2 products on raw moments
    alignas(double) int bond_joint = 0; // V40: rank-2 bond-frame joint within P14
    alignas(double) int scalar_joint = 0; // V41: nonlinear 0+ x 0+ instead of V40
    alignas(double) int site_joint = 0; // V42: residual on normalized invariants, before W1
    alignas(double) int angular_transport = 0; // V43: polar and STF transport before Gram/Gaunt
    alignas(double) int ace_backbone = 0; // V44: dense products before V42 joint exchange
    alignas(double) int ace_high = 0; // V45: mixed octupole and hexadecapole orientations
    alignas(double) int mirap_s = 0; // V46: standalone MIRAP-S; no packet or Loup features
    alignas(double) int mirap_m = 0; // V47: separate degree-four tier, same conventions
    alignas(double) int facto_s = 0; // V48: Liu et al. FACTO-S reconstruction
    alignas(double) int f4 = 0; // V49: standalone Cavity A..H
    uint32_t f4tag = 0; // distinguish configurations with identical matrix shapes
    // Revision zero used discontinuous spline pieces. Its coefficients
    // cannot be interpreted as a trained cardinal quintic potential.
    static constexpr uint32_t f4_revision=0x46340100u;
    loup_f::f4::Plan f4_plan() const { return {S,n_heads,f4}; }
    static LoupFConfig f4_config(const Vocab&,int);
    void finalize_f4();
    bool valid_f4() const;
    static LoupFConfig facto_config(const Vocab&);
    void finalize_facto();
    bool valid_facto() const;
    bool mirap() const { return mirap_s || mirap_m; }
    static LoupFConfig mirap_config(const Vocab&,bool medium=false);
    void finalize_mirap();
    bool valid_mirap() const;
    static constexpr int ace_ranks=16, ace_width=34, ace_features=ace_ranks*8;
    static constexpr int high_ranks=8, high_width=34, high_features=high_ranks*8;
    __host__ __device__ int high_size() const { return ace_high ? S*high_ranks*high_width+high_features*80 : 0; }
    __host__ __device__ int high_offset(int sp=0) const { return off.total-high_size()+sp*high_ranks*high_width; }
    __host__ __device__ int ace_size() const { return ace_backbone ? S*ace_ranks*ace_width+ace_features*80 : 0; }
    __host__ __device__ int ace_offset(int sp=0) const { return high_offset()-ace_size()+sp*ace_ranks*ace_width; }
    int ace_scratch() const { return ace_features+(ace_high ? high_features : 0); }
    bool joint_base() const {
        return s1_kind==3 && p_dim==14 && sw_mode==SW_ARITH &&
               !message_pass && ordered==1 && site_rank==16 && !matrix_depth &&
               !packet_gates && spline_degree==3 && valid_spline();
    }
    bool valid_joint() const {
        return !angular_transport && !site_joint && ((bond_joint==1 && !scalar_joint) || (scalar_joint==1 && !bond_joint)) &&
               joint_base();
    }
    bool valid_site_joint() const {
        return site_joint==1 && !angular_transport && !bond_joint && !scalar_joint && !pair_context && joint_base();
    }
    bool valid_angular() const {
        return angular_transport==1 && !site_joint && !bond_joint && !scalar_joint && joint_base();
    }
    __host__ __device__ int angular_size() const { return angular_transport ? 40*S+16 : 0; }
    __host__ __device__ int angular_offset(int sp) const { return ace_offset()-angular_size()+40*sp; }
    __host__ __device__ int site_joint_offset() const { return angular_offset(0)-(site_joint ? SITE_JOINT_PARAMS : 0); }

    // Score hidden directions over all readouts, without using labels. Stable
    // ties and no RNG draws keep the base/trial initialization paired.
    template<class R> void init_site_joint(std::vector<R>& p,bool lift) const {
        double score[64]={};
        int order[64];
        for(int h=0;h<64;++h) {
            order[h]=h;
            for(int j=0;j<S*n_heads;++j) {
                double w=p[off.u_head+j*64+h];
                score[h]+=w*w;
            }
        }
        std::sort(order,order+64,[&](int a,int b){
            return score[a]==score[b] ? a<b : score[a]>score[b];
        });
        R* q=p.data()+site_joint_offset();
        for(int k=0;k<4;++k)q[k]=lift ? R(0) : R(k%2 ? -.2 : .2);
        // Layout: four amplitudes, R[4,80], S[4,80], C^T[4,80].
        for(int j=0;j<12;++j) {
            R* row=q+4+80*((j+8)%12);
            double sq=0;
            for(int d=0;d<80;++d) {
                double w=p[off.W1+d*64+order[j]];
                row[d]=R(w);
                sq+=w*w;
            }
            if(sq>0)for(int d=0;d<80;++d)row[d]=R(double(row[d])/std::sqrt(sq));
        }
    }
    __host__ __device__ int pair_kernel() const {
        return scalar_joint ? loup_f::B2P_SCALAR : bond_joint ? loup_f::B2P_JOINT : pair_context;
    }
    // Each joint variant appends its parameters after the unmodified V35 payload.
    __host__ __device__ int joint_size() const {
        return scalar_joint ? loup_f::B2P_SCALAR_PARAMS : bond_joint ? loup_f::B2P_JOINT_PARAMS : 0;
    }
    __host__ __device__ int joint_offset() const { return site_joint_offset()-joint_size(); }
    static constexpr int matrix_rank=8, matrix_layer=18*matrix_rank;
    int matrix_offset(int sp) const { return off.W1-(S-sp)*matrix_depth*matrix_layer; }
    bool valid_matrix() const {
        return (matrix_depth==1 || matrix_depth==2) && s1_kind==3 && !packet_gates && valid_spline();
    }
    __host__ __device__ int gate_copies() const { return packet_gates ? 6 : 1; }
    __host__ __device__ int packet_scratch() const { return packet_gates ? 33 : 20; }
    bool valid_packet_gates() const {
        return packet_gates==1 && s1_kind==3 && p_dim==14 && valid_spline();
    }
    int radial_width() const { return spline_knots ? G1_SPLINE : G1_NB; }
    bool valid_spline() const {
        return (spline_degree==3 || spline_degree==5) && spline_knots==G1_SPLINE &&
               shell_phase==4 && valid_shell_phase() &&
               !rotate_channels && (!site_rank || valid_site_rank());
    }
    static constexpr int planes=9, rotor_size=EdgeS1D::R0*planes;
    __host__ __device__ int rotor_offset(int sp) const { return off.W1-(S-sp)*rotor_size; }
    bool valid_rotation() const {
        return rotate_channels==1 && s1_kind==3 && !relay && !tensor_rank && valid_wide() &&
               (!site_rank || valid_site_rank()) && (!shell_phase || valid_shell_phase());
    }
    // At full hidden width store the correction itself, not two factors.
    // In particular S1-B has fewer than 64 inputs: do not allocate a
    // redundant 64x64 right factor or give it an optimizer state.
    __host__ __device__ bool direct_site() const { return site_rank==64; }
    int site_weights() const { return S*site_rank*(D_in1+(direct_site() ? 0 : H1)); }
    bool valid_site_rank() const {
        if ((site_rank!=8 && site_rank!=16 && site_rank!=32 && !direct_site()) || tensor_rank || relay) return false;
        // S1-D already transports the post-site packet through the P14
        // adjoint. The compact radial-bank messages use a different tape.
        if (s1_kind==3 || s1_kind==5) return shell_phase ? valid_shell_phase() : valid_wide();
        return s1_kind==1 && !message_pass && !shell_phase && k2<=5 && H1==64 && H_exp==16 &&
               chemical_mix==4 && !tensor_norm && valid_mix();
    }
    // All A[D,R], then all B[H,R] (factored only), immediately follow W1.
    __host__ __device__ int site_A(int sp) const { return off.W1+D_in1*(H1+sp*site_rank); }
    __host__ __device__ int site_B(int sp) const { return site_A(S)+sp*H1*site_rank; }
    template<class R>
    __host__ __device__ R site_weight(const R* p,int sp,int k,int h) const {
        R w=p[off.W1+w1_index(sp,k,h)];
        if (direct_site()) return w+p[site_A(sp)+k*H1+h];
        for (int j=0;j<site_rank;++j)
            w+=p[site_A(sp)+k*site_rank+j]*p[site_B(sp)+h*site_rank+j];
        return w;
    }
    bool valid_shell_phase() const {
        if ((s1_kind!=3 && s1_kind!=5) || basis_r2!=1 || relay || tensor_rank || !valid_wide()) return false;
        if (shell_phase==4) return !message_pass || tensor_transport();
        return !message_pass && (shell_phase==1 || shell_phase==2 || (shell_phase==3 && warp1>=0));
    }
    // Element-dependent supports (cf. ILMlip, arXiv:2611.33538, II).
    // We interpolate by *sum* of Cordero radii (doi:10.1039/B801115J)
    // from 80% to 100% of the S1 list radius. No dynamic coordination,
    // extra switch or derivative of a learned threshold.
    __host__ __device__ double pair_support(double a,double b) const {
        return rc1*fmin(1.,fmax(.8,.8+(a+b-2.)/7.));
    }
    double s1_radius(int i,int j) const {
        return shell_phase==4 ? pair_support(kCovRad[sp_z[i]],kCovRad[sp_z[j]]) : rc1;
    }
    bool valid_tensor_rank() const {
        return (tensor_rank==4 || tensor_rank==8) && !relay && s1_kind==3 && valid_wide();
    }
    int pooled_stride() const { return tensor_rank*16; }
    int pooled_offset(int sp) const { return mix_offset(0)-(S-sp)*pooled_stride(); }
    bool valid_relay() const {
        return (relay==1 || relay==2) && s1_kind==3 && valid_wide();
    }
    int relay_stride() const { return relay==2 ? 15 : relay ? 3 : 0; }
    int relay_offset(int sp) const { return mix_offset(0)-(S-sp)*relay_stride(); }
    bool valid_tensor_norm() const {
        return tensor_norm>0 && tensor_norm<=16 && chemical_mix==4 &&
               !message_pass && valid_mix();
    }
    bool valid_compression() const {
        return invariant_compression>0 && invariant_compression<=1 && valid_mix() &&
               (cutoff_order==2 || (cutoff_order==4 && chemical_mix==1));
    }
    bool wide() const { return s1_kind>=3 && s1_kind<=5; }
    int max_k2() const { return s1_kind==5 ? 8 : 6; }
    static constexpr int cross_stride=16*13;
    static constexpr int field_dim=24;
    bool field_energy() const { return message_pass==10; }
    bool pair_energy() const { return p_dim && !radial_bank() && !field_energy(); }
    bool split_transport() const { return message_pass==11; }
    bool adaptive_transport() const { return message_pass==9 || split_transport(); }
    bool tensor_transport() const { return message_pass==5 || adaptive_transport(); }
    // V33 places a second [W_basis2,G_pair2] block immediately after the first.
    // The pair term retains the original offsets, including on trunk transfer.
    int transport_shift() const { return split_transport() ? 4*(G1_NB+n_pairs) : 0; }
    bool wide_transport() const {
        return (s1_kind==3 || s1_kind==5) && p_dim==14 && !relay && !tensor_rank &&
               (tensor_transport() || (field_energy() && sw_mode==SW_ARITH && !shell_phase));
    }
    bool valid_wide() const {
        if (s1_kind==5 && (spline_knots!=G1_SPLINE || shell_phase!=4 || packet_gates)) return false;
        return wide() && k2==max_k2() && H1==64 && H_exp==16 && chemical_mix==4 &&
               !tensor_norm && !invariant_compression && !refine && cutoff_order==2 &&
               ordered>=0 && ordered<=2 && local_trial_shape();
    }
    bool valid_mix() const {
        if (wide()) return valid_wide();
        // V20 keeps the directed S1 kernel. The second radial bank
        // replaces (rather than augments) the P14 pair readout.
        if (message_pass)
            return chemical_mix==4 && cutoff_order==2 && !invariant_compression &&
                   ordered && valid_ordered() && valid_message_pass();
        return (chemical_mix==1 || (cutoff_order==2 && (chemical_mix==3 || (chemical_mix==2 && p_dim==14) ||
                (asymmetric_mix() && !invariant_compression)))) &&
               local_trial_shape() && !refine && (!ordered || valid_ordered());
    }
    __host__ __device__ int mix_size() const { return RTOT*G1_N_BASIS1; }
    // At the V17 parameter budget, V19 uses two even and two odd terms
    // under endpoint exchange. Term-major packing preserves the V14 block.
    __host__ __device__ bool asymmetric_mix() const { return chemical_mix>=4 && chemical_mix<=6; }
    // V23 spans the entire directed filter space in the physical basis.
    // The rank-eight component remains the prior for unobserved pairs.
    __host__ __device__ bool free_pairs() const { return chemical_mix==6; }
    static constexpr double pair_scale=0.125;
    __host__ __device__ int pair_weights() const { return S*S*RTOT*G1_NB; }
    __host__ __device__ int pair_offset(int i,int j) const {
        return mix_offset(0)-pair_weights()+(i*S+j)*RTOT*G1_NB;
    }
    // V22: spend one exchange-even term on independent center and sender
    // main effects. Unlike a product, each learns even when the other role
    // has never been observed. The two skew terms are still independent.
    __host__ __device__ bool role_term(int l) const { return chemical_mix==5 && l==1; }
    static constexpr double role_scale = 0.25;
    __host__ __device__ bool skew_term(int l) const { return asymmetric_mix() && l>=2; }
    __host__ __device__ int mix_terms() const { return chemical_mix>=3 ? 4 : 1; }
    int mix_rows() const { return asymmetric_mix() ? S*S : n_pairs; }
    __host__ __device__ int mix_weights() const { return 2*mix_terms()*S*mix_size(); }
    __host__ __device__ int mix_offset(int sp,int term=0) const {
        return joint_offset()-(ordered ? order_size() : 0)-mix_weights()+2*(term*S+sp)*mix_size();
    }
    template<class T>
    __host__ __device__ T radial_mix(const T* p,int i,int j,int q) const {
        T m=p[off.M_mix1+q];
        if (!chemical_mix) return m;
        for (int l=0;l<mix_terms();++l) {
            int a=mix_offset(i,l)+q,b=mix_offset(j,l)+q,n=mix_size();
            if (role_term(l)) m+=T(role_scale)*(p[a]+p[b+n]);
            else if (skew_term(l)) {
                if (i!=j) m+=p[a]*p[b+n]-p[b]*p[a+n];
            } else m=m+p[a]*p[b+n]+p[b]*p[a+n];
        }
        return m;
    }
    // V16: element-specific shape shifts, shared across every partner.
    // Zero shifts lift V14 exactly. The pair gate multiplies the full sum.
    __host__ __device__ int second_offset(int sp) const {
        return off.G_pair2 + n_pairs*4 + sp*4*G1_NB;
    }
    template<class T>
    __host__ __device__ T second_basis(const T* p,int i,int j,int q) const {
        T w=p[off.W_basis2+q];
        if (chemical_mix==2) w+=p[second_offset(i)+q]+p[second_offset(j)+q];
        return w;
    }
    bool local_trial_shape() const {
        return (s1_kind == 1 || wide()) && s1_regime == 1 && k2 >= 4 && k2 <= max_k2() &&
               ((p_dim == 0 && sw_mode == SW_NONE) ||
                (p_dim == 14 && (sw_mode == SW_PROD || sw_mode == SW_ARITH))) &&
               (!message_pass || wide_transport()) && !pair_context && !extra_gaunt && !private_width && !overlap_bank &&
               !coll_on && !tail_k;
    }
    bool valid_refine() const { return refine==1 && !ordered && local_trial_shape(); }
    bool valid_ordered() const {
        return (ordered==1 || ordered==2) && !refine &&
               (local_trial_shape() || (message_pass>=7 && k2>=4 && k2<=6 && valid_message_pass()));
    }
    // One receiver and either one shared sender (V11) or one sender
    // per named DFT surface (V12). MD compiles only the selected surface.
    __host__ __device__ int senders() const { return ordered==2 ? n_heads : 1; }
    __host__ __device__ int order_size() const { return (1+senders())*RTOT*S; }
    __host__ __device__ int order_offset(int sp) const { return joint_offset()-(1+senders())*RTOT*(S-sp); }
    __host__ __device__ int sender_offset(int sp,int head) const {
        return order_offset(sp)+(1+(ordered==2 ? head : 0))*RTOT;
    }
    template<class T>
    __host__ __device__ T order_gain(const T* p,int i,int j,int r,int head) const {
        return T(1)+p[order_offset(i)+r]*p[sender_offset(j,head)+r];
    }
    __host__ __device__ int refine_offset(int sp) const { return off.total-8*(S-sp); }
    bool radial_bank() const { return message_pass>=6 && message_pass<=8; }
    int filters2() const { return radial_bank() ? 12 : 4; }
    int message_stride() const {
        if (adaptive_transport()) return cross_stride;
        if (field_energy()) return field_dim*32;
        return radial_bank() ? (message_pass>=7 ? 12 : 0) : (message_pass ? 8 : 0);
    }
    int message_size() const { return S*message_stride(); }
    // Messages precede the S1 factor matrices and directional gains.
    int message_offset() const {
        return joint_offset()-message_size()-(chemical_mix ? mix_weights() : 0)-(ordered ? order_size() : 0);
    }
    bool valid_message_pass() const {
        if (wide_transport()) return valid_wide();
        return message_pass >= 1 && message_pass <= 8 && (!radial_bank() || sw_mode==SW_ARITH) &&
               s1_kind == 1 && s1_regime == 1 &&
               p_dim == 14 && (sw_mode == SW_ARITH || sw_mode == SW_PROD) && !coll_on && !tail_k &&
               !private_width && !overlap_bank && !extra_gaunt && !pair_context;
    }
    bool valid_pair_context() const {
        return pair_context >= 1 && pair_context <= 3 && p_dim == 14 &&
               !private_width && !overlap_bank && !extra_gaunt;
    }
    template<class Real>
    float2 axial_weights(const Real* p) const {
        if (!(pair_context & loup_f::B2P_AXIAL)) return {};
        const int base = off.theta_tm + loup_f::B2P_BASE_PARAMS;
        return make_float2(float(p[base]),float(p[base+1]));
    }

    __host__ __device__ int w1_width() const { return overlap_bank ? 128 : H1 + (S-1)*private_width; }
    __host__ __device__ int w1_index(int sp, int k, int h) const {
        if (overlap_bank) return (((route[sp] >> (h/8)) & 1)*D_in1+k)*64+h;
        const int shared = H1 - private_width;
        if (h < shared) return k*shared + h;
        return (shared + sp*private_width)*D_in1 + k*private_width + (h-shared);
    }
    bool joint_bank() const { return message_pass==8 || (ordered && message_pass); }
    const char* checkpoint_magic() const {
        if (f4) return "LOUPFV49";
        if (facto_s) return "LOUPFV48";
        if (mirap_m) return "LOUPFV47";
        if (mirap_s) return "LOUPFV46";
        if (ace_high) return "LOUPFV45";
        if (ace_backbone) return "LOUPFV44";
        if (angular_transport) return "LOUPFV43";
        if (site_joint) return "LOUPFV42";
        if (scalar_joint) return "LOUPFV41";
        if (bond_joint) return "LOUPFV40";
        if (matrix_depth) return "LOUPFV39";
        if (s1_kind==5) return "LOUPFV38";
        if (spline_degree==5) return "LOUPFV37";
        if (packet_gates) return "LOUPFV36";
        if (spline_knots) return "LOUPFV35";
        if (rotate_channels) return "LOUPFV34";
        if (split_transport()) return "LOUPFV33";
        if (shell_phase==4) return "LOUPFV32";
        if (field_energy()) return "LOUPFV31";
        if (site_rank) return "LOUPFV30";
        if (shell_phase) return "LOUPFV29";
        if (wide_transport()) return "LOUPFV28";
        if (tensor_rank) return "LOUPFV27";
        if (relay) return "LOUPFV26";
        if (s1_kind==4) return "LOUPFV25";
        if (s1_kind==3) return "LOUPFV24";
        if (free_pairs()) return "LOUPFV23";
        if (chemical_mix==5) return "LOUPFV22";
        if (tensor_norm) return "LOUPFV21";
        if (asymmetric_mix()) return message_pass ? "LOUPFV20" : "LOUPFV19";
        if (invariant_compression) return "LOUPFV18";
        if (chemical_mix==3) return "LOUPFV17";
        if (chemical_mix==2) return "LOUPFV16";
        if (cutoff_order==4) return "LOUPFV15";
        if (chemical_mix) return "LOUPFV14";
        if (joint_bank()) return "LOUPFV13";
        return ordered==2 ? "LOUPFV12" : ordered ? "LOUPFV11" : refine ? "LOUPFV10" : message_pass ? "LOUPFV9" : pair_context ? "LOUPFV8" :
               extra_gaunt ? "LOUPFV7" : overlap_bank ? "LOUPFV6" : private_width ? "LOUPFV5" :
               zbl_on == 2 ? "LOUPFV4" : "LOUPFV3";
    }
    static size_t checkpoint_size(uint32_t version) {
        return version >= 49 ? sizeof(LoupFConfig) : version >= 48 ? offsetof(LoupFConfig,f4) :
               version >= 47 ? offsetof(LoupFConfig,facto_s) :
               version >= 46 ? offsetof(LoupFConfig,mirap_m) :
               version >= 45 ? offsetof(LoupFConfig,mirap_s) :
               version >= 44 ? offsetof(LoupFConfig,ace_high) :
               version >= 43 ? offsetof(LoupFConfig,ace_backbone) :
               version >= 42 ? offsetof(LoupFConfig,angular_transport) :
               version >= 41 ? offsetof(LoupFConfig,site_joint) :
               version >= 40 ? offsetof(LoupFConfig,scalar_joint) :
               version >= 39 ? offsetof(LoupFConfig,bond_joint) :
               version >= 37 ? offsetof(LoupFConfig,matrix_depth) :
               version >= 36 ? offsetof(LoupFConfig,spline_degree) :
               version >= 35 ? offsetof(LoupFConfig,packet_gates) :
               version >= 34 ? offsetof(LoupFConfig,spline_knots) :
               version >= 30 ? offsetof(LoupFConfig,rotate_channels) :
               version >= 29 ? offsetof(LoupFConfig,site_rank) :
               version >= 27 ? offsetof(LoupFConfig,shell_phase) :
               version >= 26 ? offsetof(LoupFConfig,tensor_rank) :
               version >= 21 ? offsetof(LoupFConfig,relay) :
               version >= 18 ? offsetof(LoupFConfig,tensor_norm) :
               version >= 15 ? offsetof(LoupFConfig,invariant_compression) :
               version == 14 ? offsetof(LoupFConfig,cutoff_order) :
               version >= 11 ? offsetof(LoupFConfig,chemical_mix) :
               version == 10 ? offsetof(LoupFConfig,ordered) :
               version == 9 ? offsetof(LoupFConfig,refine) :
               version == 8 ? offsetof(LoupFConfig,message_pass) :
               version == 7 ? offsetof(LoupFConfig,pair_context) :
               version == 6 ? offsetof(LoupFConfig,extra_gaunt) :
               version == 5 ? offsetof(LoupFConfig,overlap_bank) : offsetof(LoupFConfig,private_width);
    }

    void finalize_layout() {
        if (f4) return finalize_f4();
        if (facto_s) return finalize_facto();
        if (mirap()) return finalize_mirap();
        if (s1_kind == 0) {
            CG=1; R0=8; R1=6; R2=4; R3=4; R4=2; RTOT=24; OFF1=8; OFF2=26; OFF3=46; OFF4=74; M1=92;
        } else if (s1_kind == 1 || wide()) {
            auto layout=[&](auto shape) {
                CG=shape.CG; R0=shape.R0; R1=shape.R1; R2=shape.R2; R3=shape.R3; R4=shape.R4;
                RTOT=shape.RTOT; OFF1=shape.OFF1; OFF2=shape.OFF2; OFF3=shape.OFF3;
                OFF4=shape.OFF4; M1=shape.M1;
            };
            if (s1_kind==5) layout(EdgeS1F{});
            else if (s1_kind==4) layout(EdgeS1E{});
            else if (s1_kind==3) layout(EdgeS1D{});
            else layout(EdgeS1B{});
        } else {
            CG=2; R0=4; R1=4; R2=3; R3=2; R4=1; RTOT=14; OFF1=4; OFF2=16; OFF3=31; OFF4=45; M1=54;
        }
        K1 = std::min(k2, R1 * CG);
        K2 = std::min(k2, R2 * CG);
        K3 = std::min(k2, R3 * CG);
        K4 = std::min(2,  R4 * CG);

        // Invariants: R0*CG scalars + nu2 Gram + 15 or 24 nu3 Gaunt triples
        D_in1 = R0 * CG
              + gram_width(K1) + gram_width(K2) + gram_width(K3) + gram_width(K4)
              + 15 + 9*extra_gaunt;
        if (D_in1 > G1_MAX_IN1) {
            std::fprintf(stderr, "LoupFConfig: D_in1=%d > G1_MAX_IN1=%d\n", D_in1, G1_MAX_IN1);
            std::exit(1);
        }

        if (p_dim == 0) { n0 = 0; has_q = 0; n_tm = 0; }
        else if (p_dim == 8)  { n0 = 2; has_q = 0; n_tm = 20; }
        else if (p_dim == 14) {
            n0 = 3; has_q = 1;
            n_tm = field_energy() ? 32 : radial_bank() ? (message_pass==8 ? 96 : 64) :
                   loup_f::B2P_BASE_PARAMS + ((pair_context & loup_f::B2P_AXIAL) ? 2 : 0);
        }
        else if (p_dim == 16) { n0 = 5; has_q = 1; n_tm = 62; }
        else { std::fprintf(stderr, "LoupFConfig: invalid p_dim=%d\n", p_dim); std::exit(1); }

        n_pairs = (S * (S + 1)) / 2;
        if (tail_k > G1_NB) tail_k = G1_NB;

        int cur = 0;
        auto alloc = [&](int cnt) -> int { int o = cur; cur += cnt; return o; };
        off = LoupFParamOff{};
        if (s1_regime == 0) {
            off.W_rad1 = alloc(n_pairs * RTOT * G1_NB);
        } else {
            off.W_basis1 = alloc(G1_N_BASIS1 * radial_width());
            off.M_mix1   = alloc(RTOT * G1_N_BASIS1);
            if (s1_regime == 1) off.G_pair1 = alloc(n_pairs * G1_N_BASIS1);
            else                off.psi1    = alloc(S * G1_RANK_FACT * G1_N_BASIS1);
        }
        off.ez     = alloc(S * CG);
        off.Pv1    = alloc(S * (R1 * CG) * K1);
        off.Pq1    = alloc(S * (R2 * CG) * K2);
        off.Po1    = alloc(S * (R3 * CG) * K3);
        off.Ph1    = alloc(S * (R4 * CG) * K4);
        if (rotate_channels) alloc(S*rotor_size);
        if (matrix_depth) alloc(S*matrix_depth*matrix_layer);
        off.W1     = alloc(D_in1 * w1_width());
        if (site_rank) alloc(site_weights());
        off.b1     = alloc(S * H1);
        off.W_exp  = alloc(S * H1 * H_exp);
        off.b_exp  = alloc(S * H_exp);
        off.u_exp  = alloc(S * H_exp);
        off.u_head = alloc(n_heads * S * H1);

        if (p_dim > 0) {
            off.W_xs = alloc(S * (H1 + R0 * CG) * n0);
            off.b_xs = alloc(S * n0);
            off.W_xv = alloc(S * 2 * K1);
            off.W_gv = alloc(S * H1 * 2 * gate_copies());
            if (has_q) {
                off.W_xq = alloc(S * K2);
                off.W_gq = alloc(S * H1 * gate_copies());
            }
            if (sw_mode > 0) {
                off.W_sw = alloc(S * H1);
                off.b_sw = alloc(S);
            }
            off.theta_tm = alloc(n_tm);
            if (s1_regime == 0) {
                off.W_rad2 = alloc(n_pairs * 4 * G1_NB);
            } else {
                off.W_basis2 = alloc(filters2() * G1_NB);
                if (s1_regime == 1) off.G_pair2 = alloc(n_pairs * filters2());
                else                off.psi2    = alloc(S * G1_RANK_FACT * 4);
                if (chemical_mix==2) alloc(S*4*G1_NB);
                if (split_transport()) alloc(transport_shift());
            }
            if (coll_on) {
                off.chi = alloc(S);
                if (s1_regime == 0) {
                    off.W_coll = alloc(n_pairs * G1_NB);
                } else {
                    off.W_coll = alloc(G1_NB);
                    off.G_coll = alloc((s1_regime == 1) ? n_pairs : (S * G1_RANK_FACT));
                }
            }
        }
        if (tail_k > 0) off.W_tail = alloc(n_pairs * tail_k);
        if (message_size()) alloc(message_size());
        if (refine) alloc(8*S);
        if (free_pairs()) alloc(pair_weights());
        if (relay) alloc(S*relay_stride());
        if (tensor_rank) alloc(S*pooled_stride());
        if (chemical_mix) alloc(mix_weights());
        if (ordered) alloc(order_size());
        if (joint_size()) alloc(joint_size());
        if (site_joint) alloc(SITE_JOINT_PARAMS);
        if (angular_transport) alloc(angular_size());
        if (ace_backbone) alloc(ace_size());
        if (ace_high) alloc(high_size());
        off.total = cur;

        for (int k = 0; k < G1_MAX_IN1; ++k) { mu1[k] = 0.0; istd1[k] = 1.0; }
    }
};

// Device-side flat Gaunt tables (uploaded once)
struct DevGaunt {
    int n112, n222, n123, n233, n134, n224, n334;
    int idx112[G1_MAX_GAUNT], idx222[G1_MAX_GAUNT], idx123[G1_MAX_GAUNT];
    int idx233[G1_MAX_GAUNT], idx134[G1_MAX_GAUNT], idx224[G1_MAX_GAUNT], idx334[G1_MAX_GAUNT];
    double val112[G1_MAX_GAUNT], val222[G1_MAX_GAUNT], val123[G1_MAX_GAUNT];
    double val233[G1_MAX_GAUNT], val134[G1_MAX_GAUNT], val224[G1_MAX_GAUNT], val334[G1_MAX_GAUNT];
};

__constant__ DevGaunt d_G1_GAUNT;

// S1-B: pack the 4 radial projections (V, Q, O, H) into 12+20+21+18
// coordinates. Emit both incidence lists in the *same* order as the scalar
// pass: each warp lane owns a whole sum, even for repeated inputs (x*x).
// ACE-style scalar contractions (Drautz, Phys. Rev. B 99, 014104, 2019).
// Cross radial channels in the 112 and 222 blocks, including the last
// vector and quadrupole. One order for the generic oracle and warp tables.
// Insert BEFORE degree 3: reverse incidence lists terminate at lmax.
template<class VVQ, class QQQ>
__host__ __device__ inline void cross_radial_triples(VVQ vvq, QQQ qqq) {
    vvq(2,2,2); vvq(3,3,3); vvq(4,4,0);
    vvq(0,2,3); vvq(1,3,2); vvq(2,4,1);
    qqq(2,2,2); qqq(3,3,3); qqq(0,1,2);
}

template<int K, bool Extra=false, class L=EdgeS1B>
struct SiteShape {
    using Layout=L;
    static_assert(K>=4 && K<=Layout::R1 && (!Extra || K==5));
    static constexpr int vectors=K;
    static constexpr bool extra=Extra;
    static constexpr bool bank_eligible=K<6 && !Extra;
    static constexpr int nq=Layout::R2, no=Layout::R3;
    static constexpr bool rank_eligible=bank_eligible || std::is_same_v<L,EdgeS1D> || std::is_same_v<L,EdgeS1F>;
    static_assert(K<=G1_VQ_STRIDE && nq<=G1_VQ_STRIDE && 7*no<=32);
    static constexpr int Q=3*K, O=Q+5*nq, H4=O+7*no, P=H4+9*2;
    static constexpr int scalar=Layout::R0, cubic=scalar+gram_width(K)+gram_width(nq)+gram_width(no)+3;
    static constexpr int D=cubic+(Extra ? 24 : 15), H=64, pitch=D>H ? D : H;
    static_assert(D<=G1_MAX_IN1);
    struct Term { unsigned char x, y, z, degree; float weight; };
    int offset[D + P + 1];
    // Two and three reverse contributions per Gram and Gaunt term respectively.
    // Each real-harmonic pair contributes at most the sum and difference
    // azimuthal orders. The largest input pair here is 3x3 (7x7 components).
    static constexpr int max_terms = 3*(cubic-scalar)*9 + 4*(D-cubic)*(2*7*7);
    Term entries[max_terms];
};
// Keep disjoint immutable rows: models of different widths may coexist.
using SiteD=SiteShape<6,false,EdgeS1D>;
using SiteE=SiteShape<6,false,EdgeS1E>;
using SiteF=SiteShape<8,false,EdgeS1F>;
static_assert(SiteD::D==80 && SiteE::D==71 && SiteF::D==80 && SiteF::P==110);
template<class T> __device__ T d_site_terms;

template<class T>
inline void upload_site_terms(const AllGauntTables& tables) {
    constexpr int K=T::vectors;
    using Term = typename T::Term;
    std::vector<Term> rows[T::D + T::P];
    int row = T::scalar;
    auto emit = [&](int degree, int x, int y, int z = 0, float weight = 1.f) {
        auto term = [&](int a, int b, int c) -> Term {
            return {uint8_t(a), uint8_t(b), uint8_t(c), uint8_t(degree), weight};
        };
        rows[row].push_back(term(x, y, z));
        rows[T::D + x].push_back(term(row, y, z));
        rows[T::D + y].push_back(term(row, x, z));
        if (row >= T::cubic) rows[T::D + z].push_back(term(row, x, y));
    };
    constexpr int V = 0, Q = T::Q, O = T::O, H = T::H4;
    auto gram = [&](int l, int base, int width) {
        for (int a = 0; a < width; ++a)
            for (int b = a; b < width; ++b) {
                if (!gram_pair(width,a,b)) continue;
                for (int m = 0; m <= 2*l; ++m)
                    emit(l, base + m*width + a, base + m*width + b);
                ++row;
            }
    };
    gram(1,V,K); gram(2,Q,T::nq); gram(3,O,T::no); gram(4,H,2);
    auto triple = [&](const std::vector<GauntEntry>& terms, int l, int a, int b, int c) {
        auto idx = [](int base, int m) { return base + m * (base < Q ? K : base < O ? T::nq : base < H ? T::no : 2); };
        for (const auto& g : terms)
            emit(l, idx(a, g.m1), idx(b, g.m2), idx(c, g.m3), float(g.val));
        ++row;
    };
    auto both = [&](const std::vector<GauntEntry>& terms, int l, int a, int b, int c) {
        for (int k = 0; k < 2; ++k) triple(terms, l, a+k, b+k, c+k);
    };
    both(tables.g112, 2, V, V, Q); triple(tables.g112, 2, V, V+1, Q);
    both(tables.g222, 2, Q, Q, Q);
    if constexpr (T::extra) cross_radial_triples(
        [&](int a,int b,int c) { triple(tables.g112,2,V+a,V+b,Q+c); },
        [&](int a,int b,int c) { triple(tables.g222,2,Q+a,Q+b,Q+c); });
    both(tables.g123, 3, V, Q, O); both(tables.g233, 3, Q, O, O);
    both(tables.g134, 4, V, O, H); both(tables.g224, 4, Q, Q, H);
    both(tables.g334, 4, O, O, H);

    T table;
    int count = 0;
    for (int i = 0; i < T::D + T::P; ++i) {
        table.offset[i] = count;
        if (count + rows[i].size() > T::max_terms) {
            std::fprintf(stderr, "S1-B site table exceeds angular bound for K=%d\n", K);
            std::exit(1);
        }
        for (auto term : rows[i]) table.entries[count++] = term;
    }
    table.offset[T::D + T::P] = count;
    LFG1_CUDA_CHECK(cudaMemcpyToSymbol(d_site_terms<T>, &table, offsetof(T, entries) + count*sizeof(Term)));
}

inline void upload_gaunt_tables(int site_width, bool extra, int kind=1) {
    AllGauntTables T = build_exact_gaunt_tables();
    if (site_width == 8) upload_site_terms<SiteF>(T);
    if (site_width == 6) {
        if (kind==4) upload_site_terms<SiteE>(T);
        else upload_site_terms<SiteD>(T);
    }
    if (site_width == 4) upload_site_terms<SiteShape<4>>(T);
    if (site_width == 5) {
        if (extra) upload_site_terms<SiteShape<5,true>>(T);
        else upload_site_terms<SiteShape<5>>(T);
    }
    DevGaunt dg{};
    auto copy_g = [](const std::vector<GauntEntry>& src, int& cnt, int* idx, double* val) {
        cnt = std::min((int)src.size(), G1_MAX_GAUNT);
        for (int k = 0; k < cnt; ++k) {
            idx[k] = (src[k].m1) | (src[k].m2 << 8) | (src[k].m3 << 16);
            val[k] = src[k].val;
        }
    };
    copy_g(T.g112, dg.n112, dg.idx112, dg.val112);
    copy_g(T.g222, dg.n222, dg.idx222, dg.val222);
    copy_g(T.g123, dg.n123, dg.idx123, dg.val123);
    copy_g(T.g233, dg.n233, dg.idx233, dg.val233);
    copy_g(T.g134, dg.n134, dg.idx134, dg.val134);
    copy_g(T.g224, dg.n224, dg.idx224, dg.val224);
    copy_g(T.g334, dg.n334, dg.idx334, dg.val334);
    LFG1_CUDA_CHECK(cudaMemcpyToSymbol(d_G1_GAUNT, &dg, sizeof(DevGaunt)));
}

// ============================================================================
// 2. Unpack flat theta_tm[n_tm] <-> B2PParams (P=8:20, P=14:36, P=16:62)
// ============================================================================
template <typename Real>
struct B2PTm {
    Real S[2][5][5];
    Real V[2][2][2];
    Real Q[2];
    Real C[2][5][2];
    Real D[2][2];
};

template <typename Real>
__host__ __device__ __forceinline__ void unpack_theta_tm(
    int p_dim, const Real* th, B2PTm<Real>& P)
{
    const int ns = (p_dim == 8) ? 2 : ((p_dim == 14) ? 3 : 5);
    const int has_q = (p_dim >= 14) ? 1 : 0;
    for (int k = 0; k < 2; ++k) {
        for (int a = 0; a < 5; ++a)
            for (int b = 0; b < 5; ++b) P.S[k][a][b] = Real(0);
        for (int a = 0; a < 2; ++a)
            for (int b = 0; b < 2; ++b) P.V[k][a][b] = Real(0);
        P.Q[k] = Real(0);
        for (int a = 0; a < 5; ++a)
            for (int b = 0; b < 2; ++b) P.C[k][a][b] = Real(0);
        P.D[k][0] = P.D[k][1] = Real(0);
    }
    int idx = 0;
    for (int k = 0; k < 2; ++k) {
        for (int a = 0; a < ns; ++a)
            for (int b = a; b < ns; ++b) P.S[k][a][b] = P.S[k][b][a] = th[idx++];
        for (int a = 0; a < 2; ++a)
            for (int b = a; b < 2; ++b) P.V[k][a][b] = P.V[k][b][a] = th[idx++];
        if (has_q) P.Q[k] = th[idx++];
    }
    for (int k = 0; k < 2; ++k) {
        for (int a = 0; a < ns; ++a)
            for (int b = 0; b < 2; ++b) P.C[k][a][b] = th[idx++];
        if (has_q) {
            P.D[k][0] = th[idx++];
            P.D[k][1] = th[idx++];
        }
    }
}

#ifdef LOUPF_F64
// Only the gradcheck binary runs FP32 alongside the FP64 reference.
__device__ unsigned d_gradcheck_edge_paths;
#endif

// All lanes target the SAME parameter row. Fold a full FP32 warp across
// edges, keeping one column per lane, then issue one atomic per column.
// Never shuffle across a cutoff hole or the partial warp at the batch end.
template <typename Real, int N>
__device__ __forceinline__ void add_shared_gradient(bool complete, Real* dst, Real (&row)[N], int active=N) {
    static_assert(N == 1 || N == 8 || N == 16);
    if constexpr (std::is_same_v<Real, float>) {
        constexpr unsigned full = 0xffffffffu;
        const int lane = threadIdx.x & 31;
#ifdef LOUPF_F64
        // Two bits per row width: warp reduction and direct tail fallback.
        constexpr unsigned shift = N == 16 ? 0 : (N == 8 ? 2 : 4);
        if (!lane) atomicOr(&d_gradcheck_edge_paths, (complete ? 1u : 2u) << shift);
#endif
        if (complete) {
            #pragma unroll
            for (int h = N / 2; h; h >>= 1) {
                #pragma unroll
                for (int k = 0; k < h; ++k) {
                    const float lo = row[k], hi = row[k + h];
                    row[k] = ((lane & h) ? hi : lo)
                           + __shfl_xor_sync(full, (lane & h) ? lo : hi, h);
                }
            }
            #pragma unroll
            for (int h = 16; h >= N; h >>= 1)
                row[0] += __shfl_down_sync(full, row[0], h);
            if (lane < active) atomic_add_real(dst + lane, row[0]);
            return;
        }
    }
    #pragma unroll
    for (int k = 0; k < N; ++k) if (k<active) atomic_add_real(dst + k, row[k]);
}

// Compute Z[8] where Z[m] = x_i^T T_m x_j (exact bilinear form for P in {8, 14, 16})
// AND optionally accumulate exact adjoints into dx_i, dx_j, and g_theta_tm given hat_z[8] = dJ/dZ[m]!
template <typename Num>
__device__ __forceinline__ void b2p_bilinear_fwd_bwd(
    int p_dim, const typename ScalarOf<Num>::type* th,
    const Num xi[16], const Num xj[16],
    Num Z_out[8],
    bool do_bwd, const Num hat_z[8],
    Num dxi[16], Num dxj[16],
    typename ScalarOf<Num>::type* g_th)
{
    using Real = typename ScalarOf<Num>::type;
    const int ns = (p_dim == 8) ? 2 : ((p_dim == 14) ? 3 : 5);
    const int iv = ns;
    const int iq = ns + 6;
    const int has_q = (p_dim >= 14) ? 1 : 0;

    constexpr Real C2  = Real(0.70710678118654752440);
    constexpr Real C6  = Real(0.40824829046386301637);
    constexpr Real C26 = Real(0.81649658092772603273);

    // Precompute M(Q_i) and M(Q_j) if has_q
    Num mi[3][3], mj[3][3];
    if (has_q) {
        auto build_M = [&](const Num* q, Num M[3][3]) {
            M[0][0] =  C2 * q[0] - C6 * q[1];
            M[1][1] = -C2 * q[0] - C6 * q[1];
            M[2][2] =  C26 * q[1];
            M[0][1] = M[1][0] = C2 * q[2];
            M[0][2] = M[2][0] = C2 * q[3];
            M[1][2] = M[2][1] = C2 * q[4];
        };
        build_M(xi + iq, mi);
        build_M(xj + iq, mj);
    }

    // ---- Even channels k = 0, 1 ----
    Num vdot[2][2];
    for (int a = 0; a < 2; ++a)
        for (int b = 0; b < 2; ++b)
            vdot[a][b] = xi[iv+3*a+0]*xj[iv+3*b+0] + xi[iv+3*a+1]*xj[iv+3*b+1] + xi[iv+3*a+2]*xj[iv+3*b+2];
    Num qdot(Real(0));
    if (has_q)
        for (int c = 0; c < 5; ++c) qdot += xi[iq+c] * xj[iq+c];

    // Visit the packed upper triangles and odd channels in unpack_theta_tm
    // order, without constructing a symmetric matrix per edge.
    int th_idx = 0;
    const bool complete = __activemask() == 0xffffffffu;
    auto add_theta = [&](Num grad) {
        if constexpr (!std::is_same_v<Num, Real>) {
            Real entry[] = {grad.d};
            add_shared_gradient(complete, g_th + th_idx, entry);
        }
    };
    for (int k = 0; k < 2; ++k) {
        Num zk(Real(0));
        const Num hk = do_bwd ? hat_z[k] : Num(Real(0));
        // Scalar-scalar
        for (int a = 0; a < ns; ++a) {
            for (int b = a; b < ns; ++b) {
                Real w = th[th_idx];
                Num term = (a == b) ? (xi[a] * xj[a]) : (xi[a] * xj[b] + xi[b] * xj[a]);
                zk += w * term;
                if (do_bwd) {
                    if (g_th) add_theta(hk * term);
                    if (a == b) {
                        dxi[a] += hk * (w * xj[a]);
                        dxj[a] += hk * (w * xi[a]);
                    } else {
                        dxi[a] += hk * (w * xj[b]); dxi[b] += hk * (w * xj[a]);
                        dxj[b] += hk * (w * xi[a]); dxj[a] += hk * (w * xi[b]);
                    }
                }
                ++th_idx;
            }
        }
        // Vector-vector
        for (int a = 0; a < 2; ++a) {
            for (int b = a; b < 2; ++b) {
                Real w = th[th_idx];
                Num term = (a == b) ? vdot[a][a] : (vdot[a][b] + vdot[b][a]);
                zk += w * term;
                if (do_bwd) {
                    if (g_th) add_theta(hk * term);
                    for (int d = 0; d < 3; ++d) {
                        if (a == b) {
                            dxi[iv+3*a+d] += hk * (w * xj[iv+3*a+d]);
                            dxj[iv+3*a+d] += hk * (w * xi[iv+3*a+d]);
                        } else {
                            dxi[iv+3*a+d] += hk * (w * xj[iv+3*b+d]);
                            dxi[iv+3*b+d] += hk * (w * xj[iv+3*a+d]);
                            dxj[iv+3*b+d] += hk * (w * xi[iv+3*a+d]);
                            dxj[iv+3*a+d] += hk * (w * xi[iv+3*b+d]);
                        }
                    }
                }
                ++th_idx;
            }
        }
        // Quadrupole-quadrupole
        if (has_q) {
            Real w = th[th_idx];
            zk += w * qdot;
            if (do_bwd) {
                if (g_th) add_theta(hk * qdot);
                for (int c = 0; c < 5; ++c) {
                    dxi[iq+c] += hk * (w * xj[iq+c]);
                    dxj[iq+c] += hk * (w * xi[iq+c]);
                }
            }
            ++th_idx;
        }
        Z_out[k] = zk;
    }

    // ---- Odd channels m = 2 + 3*k + alpha ----
    for (int k = 0; k < 2; ++k) {
        Num hk_vec[3];
        for (int al = 0; al < 3; ++al) {
            Z_out[2 + 3*k + al] = Num(Real(0));
            hk_vec[al] = do_bwd ? hat_z[2 + 3*k + al] : Num(Real(0));
        }
        // Scalar-vector: C[k][a][b] * (s_ia v_jb[al] - s_ja v_ib[al])
        for (int a = 0; a < ns; ++a) {
            for (int b = 0; b < 2; ++b) {
                Real w = th[th_idx];
                Num g_acc(Real(0));
                for (int al = 0; al < 3; ++al) {
                    Num term = xi[a] * xj[iv + 3*b + al] - xj[a] * xi[iv + 3*b + al];
                    Z_out[2 + 3*k + al] += w * term;
                    if (do_bwd) {
                        Num ha = hk_vec[al];
                        g_acc += ha * term;
                        dxi[a]           += ha * (w * xj[iv + 3*b + al]);
                        dxj[iv + 3*b + al] += ha * (w * xi[a]);
                        dxj[a]           -= ha * (w * xi[iv + 3*b + al]);
                        dxi[iv + 3*b + al] -= ha * (w * xj[a]);
                    }
                }
                if (do_bwd && g_th) add_theta(g_acc);
                ++th_idx;
            }
        }
        // Vector-quadrupole: D[k][b] * (v_ib^T M(Q_j) e_al - v_jb^T M(Q_i) e_al)
        if (has_q) {
            for (int b = 0; b < 2; ++b) {
                Real w = th[th_idx];
                Num g_acc(Real(0));
                for (int al = 0; al < 3; ++al) {
                    Num t_ij = xi[iv+3*b+0]*mj[0][al] + xi[iv+3*b+1]*mj[1][al] + xi[iv+3*b+2]*mj[2][al];
                    Num t_ji = xj[iv+3*b+0]*mi[0][al] + xj[iv+3*b+1]*mi[1][al] + xj[iv+3*b+2]*mi[2][al];
                    Num term = t_ij - t_ji;
                    Z_out[2 + 3*k + al] += w * term;
                    if (do_bwd) {
                        Num ha = hk_vec[al];
                        g_acc += ha * term;
                        Num hw = ha * w;
                        for (int be = 0; be < 3; ++be) {
                            dxi[iv+3*b+be] += hw * mj[be][al];
                            dxj[iv+3*b+be] -= hw * mi[be][al];
                        }
                        // Backprop through M(Q_j) (+hw * v_ib) and M(Q_i) (-hw * v_jb)
                        auto add_dM_to_dQ = [&](Num sgn_hw, const Num* v, Num* dq) {
                            if (al == 0) {
                                dq[0] += sgn_hw * (C2 * v[0]);
                                dq[1] += sgn_hw * (-C6 * v[0]);
                                dq[2] += sgn_hw * (C2 * v[1]);
                                dq[3] += sgn_hw * (C2 * v[2]);
                            } else if (al == 1) {
                                dq[0] += sgn_hw * (-C2 * v[1]);
                                dq[1] += sgn_hw * (-C6 * v[1]);
                                dq[2] += sgn_hw * (C2 * v[0]);
                                dq[4] += sgn_hw * (C2 * v[2]);
                            } else {
                                dq[1] += sgn_hw * (C26 * v[2]);
                                dq[3] += sgn_hw * (C2 * v[0]);
                                dq[4] += sgn_hw * (C2 * v[1]);
                            }
                        };
                        add_dM_to_dQ( hw, xi + iv + 3*b, dxj + iq);
                        add_dM_to_dQ(-hw, xj + iv + 3*b, dxi + iq);
                    }
                }
                if (do_bwd && g_th) add_theta(g_acc);
                ++th_idx;
            }
        }
    }
}

// ============================================================================
// 3. Flat Mini-Batch GPU Buffers & Model Scratch
// ============================================================================
// Training policy, not part of the checkpoint. Wu et al., arXiv:2612.16718,
// Eq. S29: absolute errors, virial per atom, counts of labelled frames/sites.
struct Objective {
    bool absolute = false;
    bool virial_atom = false;
    bool atoms = false;
};

template <typename Real>
struct DevBatch {
    int B = 0, N = 0, E1 = 0, E2 = 0, Et = 0;
    size_t cap_B = 0, cap_N = 0, cap_E1 = 0, cap_E2 = 0, cap_Et = 0;

    int *atom_sp = nullptr, *atom_fr = nullptr, *atom_hd = nullptr;
    int *e1_i = nullptr, *e1_j = nullptr, *e1_fr = nullptr;
    int *e1_row = nullptr, *fr_ptr = nullptr;
    std::vector<int> h_row, h_ptr;
    int *e2_i = nullptr, *e2_j = nullptr, *e2_fr = nullptr;
    int *et_i = nullptr, *et_j = nullptr, *et_fr = nullptr;
    Real *e1_d = nullptr, *e2_d = nullptr, *et_d = nullptr; // [3 * E]

    // Targets & frame metadata
    int *fr_n = nullptr, *fr_hd = nullptr, *fr_hasE = nullptr, *fr_hasF = nullptr, *fr_hasS = nullptr;
    Real *fr_w = nullptr, *fr_vol = nullptr, *fr_Eref = nullptr, *fr_Sref = nullptr;
    Real *at_Fref = nullptr;

    // Reusable host staging vectors (avoid heap churn per minibatch!)
    std::vector<int> h_sp, h_afr, h_ahd;
    std::vector<int> h_e1i, h_e1j, h_e1f, h_e2i, h_e2j, h_e2f, h_eti, h_etj, h_etf;
    std::vector<Real> h_e1d, h_e2d, h_etd, h_Fref;
    std::vector<int> h_fn, h_fhd, h_hE, h_hF, h_hS;
    // Include nE, nF, nW in the existing transfer. A captured launch then
    // observes the current masks even when B and N don't change on replay.
    const int* labels() const { return fr_n + B; }
    std::vector<Real> h_fw, h_fv, h_Eref, h_Sref;

    ~DevBatch() { free_all(); }

    void free_all() {
        auto f = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        f(atom_sp); f(atom_fr); f(atom_hd);
        f(e1_row); f(fr_ptr);
        f(e1_i); f(e1_j); f(e1_fr); f(e2_i); f(e2_j); f(e2_fr); f(et_i); f(et_j); f(et_fr);
        f(e1_d); f(e2_d); f(et_d);
        f(fr_n); f(fr_hd); f(fr_hasE); f(fr_hasF); f(fr_hasS);
        f(fr_w); f(fr_vol); f(fr_Eref); f(fr_Sref); f(at_Fref);
        B = N = E1 = E2 = Et = 0;
        cap_B = cap_N = cap_E1 = cap_E2 = cap_Et = 0;
    }

    void ensure_caps(size_t nB, size_t nN, size_t nE1, size_t nE2, size_t nEt) {
        auto realloc_buf = [](auto*& p, size_t cnt) {
            using Elem = typename std::remove_pointer<typename std::decay<decltype(p)>::type>::type;
            if (p) cudaFree(p);
            LFG1_CUDA_CHECK(cudaMalloc(&p, std::max<size_t>(1, cnt) * sizeof(Elem)));
        };
        if (nB > cap_B) {
            cap_B = std::max<size_t>(nB, cap_B * 3 / 2 + 8);
            realloc_buf(fr_n, cap_B + 3); realloc_buf(fr_hd, cap_B);
            realloc_buf(fr_hasE, cap_B); realloc_buf(fr_hasF, cap_B); realloc_buf(fr_hasS, cap_B);
            realloc_buf(fr_w, cap_B); realloc_buf(fr_vol, cap_B);
            realloc_buf(fr_Eref, cap_B); realloc_buf(fr_Sref, 6 * cap_B);
        }
        if (nN > cap_N) {
            cap_N = std::max<size_t>(nN, cap_N * 3 / 2 + 64);
            realloc_buf(atom_sp, cap_N); realloc_buf(atom_fr, cap_N); realloc_buf(atom_hd, cap_N);
            realloc_buf(at_Fref, 3 * cap_N);
        }
        if (nE1 > cap_E1) {
            cap_E1 = std::max<size_t>(nE1, cap_E1 * 3 / 2 + 256);
            realloc_buf(e1_i, cap_E1); realloc_buf(e1_j, cap_E1);
            realloc_buf(e1_fr, cap_E1); realloc_buf(e1_d, 3 * cap_E1);
        }
        if (nE2 > cap_E2) {
            cap_E2 = std::max<size_t>(nE2, cap_E2 * 3 / 2 + 256);
            realloc_buf(e2_i, cap_E2); realloc_buf(e2_j, cap_E2);
            realloc_buf(e2_fr, cap_E2); realloc_buf(e2_d, 3 * cap_E2);
        }
        if (nEt > cap_Et) {
            cap_Et = std::max<size_t>(nEt, cap_Et * 3 / 2 + 64);
            realloc_buf(et_i, cap_Et); realloc_buf(et_j, cap_Et);
            realloc_buf(et_fr, cap_Et); realloc_buf(et_d, 3 * cap_Et);
        }
    }

    // Input normalization needs only S1 geometry and atom/head identity.
    template<bool FeaturesOnly=false>
    void upload(const std::vector<const Frame*>& frs, const Vocab& vocab) {
        B = (int)frs.size();
        h_sp.clear(); h_afr.clear(); h_ahd.clear();
        h_e1i.clear(); h_e1j.clear(); h_e1f.clear(); h_e1d.clear();
        h_e2i.clear(); h_e2j.clear(); h_e2f.clear(); h_e2d.clear();
        h_eti.clear(); h_etj.clear(); h_etf.clear(); h_etd.clear();
        h_Fref.clear();
        h_fhd.resize(B);
        if constexpr (!FeaturesOnly) {
            h_fn.resize(B + 3); h_hE.resize(B); h_hF.resize(B); h_hS.resize(B);
            h_fn[B] = h_fn[B+1] = h_fn[B+2] = 0;
            h_fw.resize(B); h_fv.resize(B); h_Eref.resize(B); h_Sref.assign(6 * B, Real(0));
        }

        const bool mirap_rows=!vocab.mirap_stats.empty();
        if (mirap_rows) { h_row.clear(); h_ptr.resize(B+1); }
        int a_off = 0;
        for (int b = 0; b < B; ++b) {
            const Frame& fr = *frs[b];
            h_fhd[b] = fr.head_id;

            double e0_sum = 0.0;
            for (int i = 0; i < fr.n; ++i) {
                h_sp.push_back(fr.sp[i]);
                h_afr.push_back(b);
                h_ahd.push_back(fr.head_id);
                if constexpr (FeaturesOnly) continue;
                if (!vocab.e0.empty()) e0_sum += vocab.e0[(size_t)fr.head_id * vocab.S + fr.sp[i]];
                for (int d = 0; d < 3; ++d) {
                    double fz = ((size_t)(3*i+d) < fr.F_zbl.size()) ? fr.F_zbl[3*i+d] : 0.0;
                    double ft = (fr.has_F ? fr.F[3*i+d] : 0.0) - fz;
                    h_Fref.push_back(Real(ft));
                }
            }
            if constexpr (!FeaturesOnly) {
                h_fn[b] = fr.n;
                h_hE[b] = fr.has_E ? 1 : 0; h_hF[b] = fr.has_F ? 1 : 0; h_hS[b] = fr.has_S ? 1 : 0;
                h_fw[b] = Real(fr.weight); h_fv[b] = Real(fr.vol);
                h_fn[B] += h_hE[b];
                h_fn[B+1] += fr.has_F ? fr.n : 0;
                h_fn[B+2] += fr.has_S && h_fv[b] > Real(1e-9);
                h_Eref[b] = Real((fr.has_E ? fr.E : 0.0) - e0_sum - fr.E_zbl);
                if (fr.has_S && fr.vol > 1e-9) {
                    double s6[6] = {fr.S[0], fr.S[4], fr.S[8], fr.S[1], fr.S[2], fr.S[5]};
                    for (int k = 0; k < 6; ++k) h_Sref[6*b + k] = Real(s6[k] * fr.vol - fr.W_zbl[k]);
                }
            }

            auto append_csr = [&](const EdgeList& el, std::vector<int>& ei, std::vector<int>& ej,
                                  std::vector<int>& ef, std::vector<Real>& ed) {
                if (el.row.size() < (size_t)(fr.n + 1)) return;
                for (int i = 0; i < fr.n; ++i) {
                    for (int e = el.row[i]; e < el.row[i + 1]; ++e) {
                        ei.push_back(a_off + i);
                        ej.push_back(a_off + el.col[e]);
                        ef.push_back(b);
                        ed.push_back(Real(el.dx[e]));
                        ed.push_back(Real(el.dy[e]));
                        ed.push_back(Real(el.dz[e]));
                    }
                }
            };
            if (mirap_rows) {
                h_ptr[b]=a_off;
                const int start=int(h_e1i.size());
                for (int i=0;i<fr.n;++i) h_row.push_back(start+fr.csr1.row[i]);
            }
            append_csr(fr.csr1, h_e1i, h_e1j, h_e1f, h_e1d);
            if constexpr (!FeaturesOnly) {
                append_csr(fr.csr2, h_e2i, h_e2j, h_e2f, h_e2d);
                append_csr(fr.csr_tail, h_eti, h_etj, h_etf, h_etd);
            }
            a_off += fr.n;
        }
        N = a_off; E1 = (int)h_e1i.size(); E2 = (int)h_e2i.size(); Et = (int)h_eti.size();
        const size_t old_B=cap_B, old_N=cap_N;
        ensure_caps(std::max(1, B), std::max(1, N), std::max(1, E1),
                    FeaturesOnly ? 0 : std::max(1, E2), FeaturesOnly ? 0 : std::max(1, Et));

        auto cpy = [](auto* dst, const auto& vec) {
            using Elem = typename std::decay<decltype(vec)>::type::value_type;
            if (!vec.empty())
                LFG1_CUDA_CHECK(cudaMemcpyAsync(dst, vec.data(), vec.size() * sizeof(Elem), cudaMemcpyHostToDevice));
        };
        cpy(atom_sp, h_sp); cpy(atom_fr, h_afr); cpy(atom_hd, h_ahd);
        cpy(e1_i, h_e1i); cpy(e1_j, h_e1j); cpy(e1_fr, h_e1f); cpy(e1_d, h_e1d);
        cpy(fr_hd, h_fhd);
        if (mirap_rows) {
            h_row.push_back(E1); h_ptr[B]=N;
            auto resize=[](int*& p,size_t cap) {
                if (p) LFG1_CUDA_CHECK(cudaFree(p));
                LFG1_CUDA_CHECK(cudaMalloc(&p,(cap+1)*sizeof(int)));
            };
            if (!e1_row || old_N<cap_N) resize(e1_row,cap_N);
            if (!fr_ptr || old_B<cap_B) resize(fr_ptr,cap_B);
            cpy(e1_row,h_row); cpy(fr_ptr,h_ptr);
        }
        if constexpr (FeaturesOnly) return;
        cpy(e2_i, h_e2i); cpy(e2_j, h_e2j); cpy(e2_fr, h_e2f); cpy(e2_d, h_e2d);
        cpy(et_i, h_eti); cpy(et_j, h_etj); cpy(et_fr, h_etf); cpy(et_d, h_etd);
        cpy(fr_n, h_fn); cpy(fr_hasE, h_hE); cpy(fr_hasF, h_hF); cpy(fr_hasS, h_hS);
        cpy(fr_w, h_fw); cpy(fr_vol, h_fv); cpy(fr_Eref, h_Eref); cpy(fr_Sref, h_Sref); cpy(at_Fref, h_Fref);
    }
};

template <typename Real>
__global__ void k_fill_ones(Real* dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = Real(1);
}

// ============================================================================
// 4. Unified Templated Forward & Backward CUDA Kernels (Num = Real | Dual<Real>)
// ============================================================================

// Thread-local intermediates reused by the parameter adjoint, never stored per edge.
template <typename Num, int Channels>
struct RadialBasis {
    Num phi[G1_NB], raw[Channels];
    typename ScalarOf<Num>::type gate[Channels];
    int first = 0;
};

// Specialize the layout, not species, angular masks, or cutoffs.
template<int Fast>
__device__ __forceinline__ decltype(auto) edge_shape(const LoupFConfig& cfg) {
    if constexpr (Fast==7 || Fast==8) return EdgeS1F{};
    else if constexpr (Fast==4) return EdgeS1E{};
    else if constexpr (Fast==3 || Fast>=5) return EdgeS1D{};
    else if constexpr (Fast==1) return EdgeS1B{};
    else return (cfg);
}

// For training, form the S1 table on device once per step, including EMA
// evaluation. V19 has directed rows but keeps the shared symmetric G_pair1.

template<class R>
__device__ __forceinline__ void add_mix_gradient(const LoupFConfig& c,const R* p,R* grad,
                                                  int i,int j,int q,R h) {
    for (int l=0;l<c.mix_terms();++l) {
        int a=c.mix_offset(i,l)+q,b=c.mix_offset(j,l)+q,n=c.mix_size();
        if (c.role_term(l)) {
            const R value=h*R(LoupFConfig::role_scale);
            atomic_add_real(grad+a,value);
            atomic_add_real(grad+b+n,value);
            continue;
        }
        if (c.skew_term(l) && i==j) continue;
        atomic_add_real(grad+a,h*p[b+n]); atomic_add_real(grad+b+n,h*p[a]);
        R ht=c.skew_term(l) ? -h : h;
        atomic_add_real(grad+b,ht*p[a+n]); atomic_add_real(grad+a+n,ht*p[b]);
    }
}

template<bool Reverse,int R,int Width=G1_NB>
__global__ void k_g1_chemical_table(LoupFConfig c,const float* __restrict__ p,
                                    float* __restrict__ table,float* __restrict__ grad) {
    constexpr int G1_PAIR_ROW=R*Width;
    int i=blockIdx.x,j=blockIdx.y;
    if (!c.asymmetric_mix() && i>j) return;
    int pid=g1_sym_pair(i,j,c.S),t=threadIdx.x;
    auto* gate=p+c.off.G_pair1+pid*G1_N_BASIS1;
    auto* row=table+(c.asymmetric_mix() ? i*c.S+j : pid)*G1_PAIR_ROW;
    if constexpr (!Reverse) {
        // Form each chemical coefficient only once for all eight projections.
        constexpr int B=G1_N_BASIS1;
        __shared__ float coeff[R][B];
        coeff[t/B][t%B]=c.radial_mix(p,i,j,t)*gate[t%B];
        __syncthreads();
        if (t>=G1_PAIR_ROW) return;
        int r=t/Width,k=t%Width;
        float y=0;
        #pragma unroll
        for (int b=0;b<B;++b)
            y+=coeff[r][b]*p[c.off.W_basis1+b*Width+k];
        if (c.free_pairs()) y+=float(c.pair_scale)*p[c.pair_offset(i,j)+t];
        row[t]=y;
    } else {
        // Contract one pair per CTA before hitting shared W_basis1.
        constexpr int B=G1_N_BASIS1;
        static_assert(B>=Width && R>=Width);
        __shared__ float h[R][Width], coeff[R][B], dg[R][B];
        float dy=t<G1_PAIR_ROW ? row[t] : 0;
        if(t<G1_PAIR_ROW) h[t/Width][t%Width]=dy;
        if (!__syncthreads_or(dy!=0)) return;
        if (c.free_pairs() && t<G1_PAIR_ROW)
            grad[c.pair_offset(i,j)+t]+=float(c.pair_scale)*dy;
        int r=t/B,b=t%B;
        float dm=0;
        #pragma unroll
        for(int k=0;k<Width;++k) dm+=h[r][k]*p[c.off.W_basis1+b*Width+k];
        float m=c.radial_mix(p,i,j,t),g=gate[b];
        coeff[r][b]=m*g;
        dg[r][b]=dm*m;
        atomicAdd(grad+c.off.M_mix1+t,dm*g);
        add_mix_gradient(c,p,grad,i,j,t,dm*g);
        __syncthreads();
        if (t<B*Width) {
            int k=t/B;
            float dw=0;
            #pragma unroll
            for(int q=0;q<R;++q) dw+=h[q][k]*coeff[q][b];
            atomicAdd(grad+c.off.W_basis1+b*Width+k,dw);
        }
        if (t<B) {
            float sum=0;
            #pragma unroll
            for(int q=0;q<R;++q) sum+=dg[q][b];
            // Reciprocal rows in V19 share one gate adjoint.
            auto* g=grad+c.off.G_pair1+pid*B+b;
            if (c.asymmetric_mix()) atomicAdd(g,sum);
            else *g+=sum;
        }
    }
}

// A common phase axis at 2.3 A, or adapt its r^4 term to the sum of
// covalent radii (Cordero et al., doi:10.1039/B801115J). Bound the shift
// so atypical radii do not remove resolution from the rest of the shell.
__host__ __device__ inline double shell_parameter(int phase, double warp, double a, double b) {
    if (phase==3) {
        // For short pairs make the rational coordinate locally proportional
        // to (r/(Ri+Rj))^2. Never reduce resolution at larger radii than
        // the unwarped map for species with Ri+Rj >= 2.5 A.
        double q=2.5/(a+b);
        return fmin(warp,fmax(0.,q*q-1.));
    }
    double q=2.3/(a+b), q2=q*q;
    return (1.+warp)*fmin(4.,fmax(.25,q2*q2));
}

static __device__ __constant__ double d_shell_radii[MAX_Z+1];
inline void upload_shell_radii() {
    LFG1_CUDA_CHECK(cudaMemcpyToSymbol(d_shell_radii,kCovRad,sizeof(kCovRad)));
}

__device__ __forceinline__ double s1_edge_radius(const LoupFConfig& cfg,int i,int j) {
    return cfg.shell_phase==4 ? cfg.pair_support(d_shell_radii[cfg.sp_z[i]],d_shell_radii[cfg.sp_z[j]]) : cfg.rc1;
}

template<int Fast> constexpr int edge_stencil = Fast<5 ? G1_NB : (Fast==6 || Fast==8) ? 6 : 4;

// Only primal force evaluation needs explicit radial derivatives. Dual tangents
// already propagate through the values and must not be differentiated again.
template <bool NeedDr2, int Fast, bool Compiled, typename Num>
__device__ __forceinline__ void eval_s1_rad_edge(
    const LoupFConfig& cfg, const typename ScalarOf<Num>::type* P,
    const typename ScalarOf<Num>::type* table,
    int spi, int spj, int head, Num r2, double rc, RadialBasis<Num, G1_N_BASIS1>& basis,
    Num p_out[G1_MAX_RTOT], Num* dp_out = nullptr)
{
    using Real = typename ScalarOf<Num>::type;
    const auto& shape = edge_shape<Fast>(cfg);
    auto& phi = basis.phi;
    Num dphi[G1_NB];
    Real warp=Real(cfg.warp1), gain=Real(0);
    if (cfg.shell_phase==2 || cfg.shell_phase==3) {
        const Real phase=Real(shell_parameter(cfg.shell_phase,cfg.warp1,
                                             d_shell_radii[cfg.sp_z[spi]],d_shell_radii[cfg.sp_z[spj]]));
        if (cfg.shell_phase==3) warp=phase;
        else gain=phase;
    } else if (cfg.shell_phase==1) gain=Real(1)+warp;
    constexpr int width=Fast>=5 ? G1_SPLINE : G1_NB, live=edge_stencil<Fast>;
    if constexpr (Fast>=5)
        basis.first=eval_spline_basis<live>(r2,Real(1.0/(rc*rc)),warp,phi,dphi);
    else
        eval_cheb_basis(r2, Real(1.0 / rc), Real(1.0 / (rc * rc)),
                        cfg.basis_r2, warp, phi, dphi, cfg.cutoff_order,gain);
    const int pid = Compiled && cfg.asymmetric_mix() ? spi*cfg.S+spj : g1_sym_pair(spi, spj, cfg.S);
    if (Compiled || shape.s1_regime == 0) {
        const Real* W = (Compiled ? table : P + cfg.off.W_rad1) + (size_t)pid * shape.RTOT * width + basis.first;
        for (int r = 0; r < shape.RTOT; ++r) {
            Num sv(Real(0)), sdv(Real(0));
            for (int k = 0; k < live; ++k) {
                Real w = W[r * width + k];
                sv += w * phi[k];
                if constexpr (NeedDr2) sdv += w * dphi[k];
            }
            Real gain=Compiled && cfg.ordered ? cfg.order_gain(P,spi,spj,r,head) : Real(1);
            p_out[r] = sv*gain;
            if constexpr (NeedDr2) dp_out[r] = sdv*gain;
        }
    } else {
        const Real* Wb = P + cfg.off.W_basis1;
        const Real* Mm = P + cfg.off.M_mix1;
        Num bv[G1_N_BASIS1], dbv[G1_N_BASIS1];
        for (int b = 0; b < G1_N_BASIS1; ++b) {
            Real g = Real(1);
            if (shape.s1_regime == 1) {
                g = P[cfg.off.G_pair1 + pid * G1_N_BASIS1 + b];
            } else {
                const Real* pi = P + cfg.off.psi1 + spi * G1_RANK_FACT * G1_N_BASIS1;
                const Real* pj = P + cfg.off.psi1 + spj * G1_RANK_FACT * G1_N_BASIS1;
                g = pi[b] * pj[b] + pi[G1_N_BASIS1 + b] * pj[G1_N_BASIS1 + b];
            }
            Num sv(Real(0)), sdv(Real(0));
            for (int k = 0; k < live; ++k) {
                Real w = Wb[b * width + basis.first + k];
                sv += w * phi[k];
                if constexpr (NeedDr2) sdv += w * dphi[k];
            }
            basis.raw[b] = sv;
            basis.gate[b] = g;
            bv[b] = g * sv;
            if constexpr (NeedDr2) dbv[b] = g * sdv;
        }
        for (int r = 0; r < shape.RTOT; ++r) {
            Num sv(Real(0)), sdv(Real(0));
            for (int b = 0; b < G1_N_BASIS1; ++b) {
                int q=r*G1_N_BASIS1+b;
                Real m = Fast && Fast<5 ? Mm[q] : cfg.radial_mix(P,spi,spj,q);
                sv  += m * bv[b];
                if constexpr (NeedDr2) sdv += m * dbv[b];
            }
            if (!Fast && cfg.free_pairs()) {
                const Real* dw=P+cfg.pair_offset(spi,spj)+r*G1_NB;
                for (int k=0;k<G1_NB;++k) {
                    Real w=Real(cfg.pair_scale)*dw[k];
                    sv+=w*phi[k];
                    if constexpr (NeedDr2) sdv+=w*dphi[k];
                }
            }
            Real gain=cfg.ordered ? cfg.order_gain(P,spi,spj,r,head) : Real(1);
            p_out[r] = sv*gain;
            if constexpr (NeedDr2) dp_out[r] = sdv*gain;
        }
    }
}

// Helper: backprop Stage-1 radial hat_p[r] into parameter grads of W_rad1 / W_basis1 / M_mix1 / G_pair1 / psi1
template <int Fast, bool Compiled, typename Num>
__device__ __forceinline__ void bwd_s1_rad_params(
    const LoupFConfig& cfg, const typename ScalarOf<Num>::type* P,
    typename ScalarOf<Num>::type* gP,
    const typename ScalarOf<Num>::type* table, typename ScalarOf<Num>::type* gtable,
    int spi, int spj, int head, const RadialBasis<Num, G1_N_BASIS1>& basis, const Num hat_p[G1_MAX_RTOT])
{
    using Real = typename ScalarOf<Num>::type;
    const auto& shape = edge_shape<Fast>(cfg);
    const auto& phi = basis.phi;
    const int pid = Compiled && cfg.asymmetric_mix() ? spi*cfg.S+spj : g1_sym_pair(spi, spj, cfg.S);
    if (Compiled || shape.s1_regime == 0) {
        constexpr int width=Fast>=5 ? G1_SPLINE : G1_NB, live=edge_stencil<Fast>;
        int base=pid*shape.RTOT*width+basis.first;
        Real* gW = (Compiled ? gtable : gP + cfg.off.W_rad1) + base;
#ifdef LOUPF_F64
        if constexpr (Compiled) {
            unsigned mask=__activemask();
            // Pair-specific cutoffs may discard lane zero in every
            // partial warp. Report the actual mask from its first live lane.
            if (int(threadIdx.x & 31)==__ffs(mask)-1)
                atomicOr(&d_gradcheck_edge_paths,mask==0xffffffffu ? 512u : 1024u);
        }
#endif
        // A warp often visits the same pair simultaneously. Distribute its
        // coefficient adjoints over power-of-two groups. For six controls
        // XOR only bit zero, never spilling into the next span or row.
        constexpr int group=live==6 ? 2 : live;
        static_assert(live%group==0 && (group & (group-1))==0);
        const int stripe=Compiled ? int(threadIdx.x)&(group-1) : 0;
        Num ph[live];
        #pragma unroll
        for(int k=0;k<live;++k) ph[k]=phi[k];
        if constexpr (Compiled) {
            #pragma unroll
            for(int bit=1;bit<group;bit*=2) {
                #pragma unroll
                for(int k=0;k<live;++k) if (!(k&bit)) {
                    Num a=ph[k],b=ph[k+bit];
                    ph[k]=(stripe&bit)?b:a;
                    ph[k+bit]=(stripe&bit)?a:b;
                }
            }
        }
        for (int r = 0; r < shape.RTOT; ++r) {
            Real gain=Compiled && cfg.ordered ? cfg.order_gain(P,spi,spj,r,head) : Real(1), h=0;
            for (int k = 0; k < live; ++k) {
                int q=r*width+(k^stripe);
                Real partial=(hat_p[r]*ph[k]).d;
                atomic_add_real(gW+q,partial*gain);
                if (Compiled && cfg.ordered) h+=partial*table[base+q];
            }
            if (Compiled && cfg.ordered) {
                int a=cfg.order_offset(spi)+r, b=cfg.sender_offset(spj,head)+r;
                atomic_add_real(gP+a,h*P[b]);
                atomic_add_real(gP+b,h*P[a]);
            }
        }
    } else {
        const Real* Mm = P + cfg.off.M_mix1;
        Real* gWb = gP + cfg.off.W_basis1;
        Real* gMm = gP + cfg.off.M_mix1;
        const auto& raw_b = basis.raw;
        const auto& g_val = basis.gate;
        const bool complete = __activemask() == 0xffffffffu;
        Num hat_bv[G1_N_BASIS1];
        for (int b = 0; b < G1_N_BASIS1; ++b) hat_bv[b] = Num(Real(0));
        #pragma unroll 1
        for (int r = 0; r < shape.RTOT; ++r) {
            const Real gain=cfg.ordered ? cfg.order_gain(P,spi,spj,r,head) : Real(1);
            Real row[G1_N_BASIS1], h_gain=0;
            const Num adj=hat_p[r]*gain;
            #pragma unroll
            for (int b = 0; b < G1_N_BASIS1; ++b) {
                const Real partial=(hat_p[r] * (g_val[b] * raw_b[b])).d;
                int q=r*G1_N_BASIS1+b;
                const Real mix=Fast && Fast<5 ? Mm[q] : cfg.radial_mix(P,spi,spj,q);
                if ((!Fast || Fast>=5) && cfg.chemical_mix) add_mix_gradient(cfg,P,gP,spi,spj,q,partial*gain);
                if (cfg.ordered) h_gain+=partial*mix;
                row[b]=partial*gain;
                hat_bv[b] += adj*mix;
            }
            if (!Fast && cfg.free_pairs()) {
                int off=cfg.pair_offset(spi,spj)+r*G1_NB;
                for (int k=0;k<G1_NB;++k) {
                    Real t=Real(cfg.pair_scale)*(hat_p[r]*phi[k]).d;
                    atomic_add_real(gP+off+k,t*gain);
                    if (cfg.ordered) h_gain+=t*P[off+k];
                }
            }
            if (cfg.ordered) {
                int a=cfg.order_offset(spi)+r, b=cfg.sender_offset(spj,head)+r;
                atomic_add_real(gP+a,h_gain*P[b]);
                atomic_add_real(gP+b,h_gain*P[a]);
            }
            add_shared_gradient(complete, gMm + r * G1_N_BASIS1, row);
        }
        for (int b = 0; b < G1_N_BASIS1; ++b) {
            Num hat_raw = hat_bv[b] * g_val[b];
            if constexpr (Fast>=5) {
                // In the FP64 oracle lanes can use different spline spans.
                for (int k=0;k<edge_stencil<Fast>;++k)
                    atomic_add_pgrad(gWb+b*G1_SPLINE+basis.first+k,hat_raw*phi[k]);
            } else {
                Real row[G1_NB];
                #pragma unroll
                for (int k = 0; k < G1_NB; ++k) row[k] = (hat_raw * phi[k]).d;
                add_shared_gradient(complete, gWb + b * G1_NB, row);
            }
            Num hat_g = hat_bv[b] * raw_b[b];
            if (shape.s1_regime == 1) {
                atomic_add_pgrad(&gP[cfg.off.G_pair1 + pid * G1_N_BASIS1 + b], hat_g);
            } else {
                const Real* pi = P + cfg.off.psi1 + spi * G1_RANK_FACT * G1_N_BASIS1;
                const Real* pj = P + cfg.off.psi1 + spj * G1_RANK_FACT * G1_N_BASIS1;
                Real* gpi = gP + cfg.off.psi1 + spi * G1_RANK_FACT * G1_N_BASIS1;
                Real* gpj = gP + cfg.off.psi1 + spj * G1_RANK_FACT * G1_N_BASIS1;
                atomic_add_pgrad(&gpi[b], hat_g * pj[b]);
                atomic_add_pgrad(&gpj[b], hat_g * pi[b]);
                atomic_add_pgrad(&gpi[G1_N_BASIS1 + b], hat_g * pj[G1_N_BASIS1 + b]);
                atomic_add_pgrad(&gpj[G1_N_BASIS1 + b], hat_g * pi[G1_N_BASIS1 + b]);
            }
        }
    }
}

// V16: a warp builds or differentiates one symmetric row. Same 4x8
// coefficient layout as MD. Reduce over neighbor edges before updating
// the common basis and species rows, including both terms for i==j.
template<bool Reverse>
__global__ void k_g1_second_table(LoupFConfig c,const float* __restrict__ p,
                                  float* __restrict__ table,float* __restrict__ grad) {
    static_assert(G1_NB==8);
    int i=blockIdx.x,j=blockIdx.y;
    if (i>j) return;
    int pid=g1_sym_pair(i,j,c.S), q=threadIdx.x;
    int gate=c.off.G_pair2+4*pid+q/G1_NB;
    auto* entry=table+32*pid+q;
    if constexpr (!Reverse) {
        *entry=c.second_basis(p,i,j,q)*p[gate];
    } else {
        float h=*entry;
        if (!__any_sync(0xffffffffu,h!=0)) return;
        float dw=h*p[gate], dg=h*c.second_basis(p,i,j,q);
        atomicAdd(grad+c.off.W_basis2+q,dw);
        atomicAdd(grad+c.second_offset(i)+q,dw);
        atomicAdd(grad+c.second_offset(j)+q,dw);
        #pragma unroll
        for (int k=G1_NB/2;k;k>>=1) dg+=__shfl_down_sync(0xffffffffu,dg,k,G1_NB);
        if (!(q%G1_NB)) grad[gate]+=dg;
    }
}

// Helper: evaluate Stage-2 4 radial channels (f0, f1, g0, g1) + derivatives wrt r2
template <typename Num, bool Compiled=false>
__device__ __forceinline__ void eval_s2_rad_edge(
    const LoupFConfig& cfg, const typename ScalarOf<Num>::type* P,
    int regime, int spi, int spj, Num r2, RadialBasis<Num, 4>& basis, Num f_out[4], Num df_out[4],
    const typename ScalarOf<Num>::type* table=nullptr)
{
    using Real = typename ScalarOf<Num>::type;
    constexpr bool primal = std::is_same_v<Num, Real>;
    Num dphi[G1_NB];
    eval_cheb_basis(r2, Real(1.0 / cfg.rc2), Real(1.0 / (cfg.rc2 * cfg.rc2)),
                    cfg.basis_r2, Real(cfg.warp2), basis.phi, dphi, cfg.cutoff_order);
    const int pid = g1_sym_pair(spi, spj, cfg.S);
    const Real* W = Compiled ? table : P+cfg.off.W_rad2;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        Num sv(Real(0)), sdv(Real(0));
        for (int k = 0; k < G1_NB; ++k) {
            int q=c*G1_NB+k;
            Real w = Compiled || !regime ? W[pid*4*G1_NB+q] : cfg.second_basis(P,spi,spj,q);
            sv += w * basis.phi[k];
            if constexpr (primal) sdv += w * dphi[k];
        }
        if (Compiled || regime == 0) {
            f_out[c] = sv;
            if constexpr (primal) df_out[c] = sdv;
        } else {
            Real g;
            if (regime == 1) g = P[cfg.off.G_pair2 + pid * 4 + c];
            else {
                const Real* pi = P + cfg.off.psi2 + spi * G1_RANK_FACT * 4;
                const Real* pj = P + cfg.off.psi2 + spj * G1_RANK_FACT * 4;
                g = pi[c] * pj[c] + pi[4 + c] * pj[4 + c];
            }
            basis.gate[c] = g;
            basis.raw[c] = sv;
            f_out[c] = g * sv;
            if constexpr (primal) df_out[c] = g * sdv;
        }
    }
}

template <typename Num, bool Compiled=false>
__device__ __forceinline__ void bwd_s2_rad_params(
    const LoupFConfig& cfg, const typename ScalarOf<Num>::type* P,
    typename ScalarOf<Num>::type* gP,
    int regime, int spi, int spj, const RadialBasis<Num, 4>& basis, const Num hat_f[4],
    typename ScalarOf<Num>::type* gtable=nullptr)
{
    using Real = typename ScalarOf<Num>::type;
    const auto& phi = basis.phi;
    const int pid = g1_sym_pair(spi, spj, cfg.S);
    if (Compiled || regime == 0) {
        Real* gW = (Compiled ? gtable : gP + cfg.off.W_rad2) + (size_t)pid * 4 * G1_NB;
        for (int c = 0; c < 4; ++c)
            for (int k = 0; k < G1_NB; ++k)
                atomic_add_pgrad(&gW[c * G1_NB + k], hat_f[c] * phi[k]);
    } else {
        Real* gWb = gP + cfg.off.W_basis2;
        const bool complete = __activemask() == 0xffffffffu;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            Num raw = basis.raw[c];
            if (regime == 1) {
                atomic_add_pgrad(&gP[cfg.off.G_pair2 + pid * 4 + c], hat_f[c] * raw);
            } else {
                const Real* pi = P + cfg.off.psi2 + spi * G1_RANK_FACT * 4;
                const Real* pj = P + cfg.off.psi2 + spj * G1_RANK_FACT * 4;
                Real* gpi = gP + cfg.off.psi2 + spi * G1_RANK_FACT * 4;
                Real* gpj = gP + cfg.off.psi2 + spj * G1_RANK_FACT * 4;
                Num hg = hat_f[c] * raw;
                atomic_add_pgrad(&gpi[c], hg * pj[c]);
                atomic_add_pgrad(&gpj[c], hg * pi[c]);
                atomic_add_pgrad(&gpi[4 + c], hg * pj[4 + c]);
                atomic_add_pgrad(&gpj[4 + c], hg * pi[4 + c]);
            }
            Num hr = hat_f[c] * basis.gate[c];
            Real row[G1_NB];
            #pragma unroll
            for (int k = 0; k < G1_NB; ++k) row[k] = (hr * phi[k]).d;
            if (cfg.chemical_mix==2) {
                for (int k=0;k<G1_NB;++k) {
                    atomic_add_real(gP+cfg.second_offset(spi)+c*G1_NB+k,row[k]);
                    atomic_add_real(gP+cfg.second_offset(spj)+c*G1_NB+k,row[k]);
                }
            }
            add_shared_gradient(complete, gWb + c * G1_NB, row);
        }
    }
}

// Helper: load dual edge vector d_ij (+ tangent u_j - u_i + U_eps * d_ij when Num == Dual<Real>)
template <typename Num>
__device__ __forceinline__ void load_edge_d(
    int e, int i, int j, int fi,
    const typename ScalarOf<Num>::type* d_arr,
    const typename ScalarOf<Num>::type* u_at,   // [3 * N] or nullptr
    const typename ScalarOf<Num>::type* U_fr,   // [6 * B] symmetric Voigt-6 or nullptr
    Num& dx, Num& dy, Num& dz)
{
    using Real = typename ScalarOf<Num>::type;
    Real x = d_arr[3*e+0], y = d_arr[3*e+1], z = d_arr[3*e+2];
    if constexpr (std::is_same<Num, Real>::value) {
        dx = x; dy = y; dz = z;
    } else {
        Real ux = (u_at ? (u_at[3*j+0] - u_at[3*i+0]) : Real(0));
        Real uy = (u_at ? (u_at[3*j+1] - u_at[3*i+1]) : Real(0));
        Real uz = (u_at ? (u_at[3*j+2] - u_at[3*i+2]) : Real(0));
        if (U_fr) {
            const Real* U = U_fr + 6 * fi; // {xx, yy, zz, xy, xz, yz}
            ux += U[0]*x + U[3]*y + U[4]*z;
            uy += U[3]*x + U[1]*y + U[5]*z;
            uz += U[4]*x + U[5]*y + U[2]*z;
        }
        dx = Dual<Real>(x, ux);
        dy = Dual<Real>(y, uy);
        dz = Dual<Real>(z, uz);
    }
}

// ---- Kernel 1: Stage-1 Edge Forward (1 thread per Stage-1 edge e) ----
template <typename Num, int Fast, bool Compiled>
__global__ void k_g1_s1_edge_fwd(
    LoupFConfig cfg, int E1,
    const int* __restrict__ e1_i, const int* __restrict__ e1_j, const int* __restrict__ e1_fr,
    const typename ScalarOf<Num>::type* __restrict__ e1_d,
    const int* __restrict__ atom_sp, const int* __restrict__ fr_hd,
    const typename ScalarOf<Num>::type* __restrict__ P,
    const typename ScalarOf<Num>::type* __restrict__ u_at,
    const typename ScalarOf<Num>::type* __restrict__ U_fr,
    Num* __restrict__ G1_out, const typename ScalarOf<Num>::type* __restrict__ table)
{
    using Real = typename ScalarOf<Num>::type;
    const auto& shape = edge_shape<Fast>(cfg);
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= E1) return;
    const int i = e1_i[e], j = e1_j[e], fi = e1_fr[e];
    const int spi = atom_sp[i], spj = atom_sp[j];
    const int lmax_i = cfg.sp_lmax[spi];

    Num dx, dy, dz;
    load_edge_d<Num>(e, i, j, fi, e1_d, u_at, U_fr, dx, dy, dz);
    Num r2 = dx*dx + dy*dy + dz*dz;
    const double rc=s1_edge_radius(cfg,spi,spj);
    if (num_val(r2) <= Real(1e-12) || num_val(r2) >= Real(rc * rc)) return;

    Num invr = num_rsqrt(r2);
    Num ux = dx * invr, uy = dy * invr, uz = dz * invr;

    Num pv[G1_MAX_RTOT];
    RadialBasis<Num, G1_N_BASIS1> basis;
    const int head=cfg.ordered==2 ? fr_hd[fi] : 0;
    eval_s1_rad_edge<false, Fast, Compiled>(cfg, P, table, spi, spj, head, r2, rc, basis, pv);

    Num* dst = G1_out + (size_t)i * shape.M1 * shape.CG;
    const Real* ez = P + cfg.off.ez + spj * shape.CG;
    auto emit = [&](int m, Num a) {
        for (int c = 0; c < shape.CG; ++c)
            atomic_add_num(&dst[m * shape.CG + c], a * ez[c]);
    };
    for (int r = 0; r < shape.R0; ++r) emit(r, pv[r]);
    for (int r = 0; r < shape.R1; ++r) {
        emit(shape.OFF1 + 3*r + 0, pv[shape.R0 + r] * ux);
        emit(shape.OFF1 + 3*r + 1, pv[shape.R0 + r] * uy);
        emit(shape.OFF1 + 3*r + 2, pv[shape.R0 + r] * uz);
    }
    {
        Num y2[5]; eval_sh2_num(ux, uy, uz, y2);
        for (int r = 0; r < shape.R2; ++r)
            for (int m = 0; m < 5; ++m) emit(shape.OFF2 + 5*r + m, pv[shape.R0 + shape.R1 + r] * y2[m]);
    }
    if (lmax_i >= 3) {
        Num y3[7]; eval_sh3_num(ux, uy, uz, y3);
        for (int r = 0; r < shape.R3; ++r)
            for (int m = 0; m < 7; ++m) emit(shape.OFF3 + 7*r + m, pv[shape.R0 + shape.R1 + shape.R2 + r] * y3[m]);
    }
    if (lmax_i >= 4) {
        Num y4[9]; eval_sh4_num(ux, uy, uz, y4);
        for (int r = 0; r < shape.R4; ++r)
            for (int m = 0; m < 9; ++m) emit(shape.OFF4 + 9*r + m, pv[shape.R0 + shape.R1 + shape.R2 + shape.R3 + r] * y4[m]);
    }
}

template<class T>
__device__ __forceinline__ T subwarp_sum(T value, unsigned mask, int width) {
    for (int h=width/2;h;h>>=1) {
        if constexpr (std::is_same_v<T,typename ScalarOf<T>::type>)
            value+=__shfl_xor_sync(mask,value,h,width);
        else {
            value.v+=__shfl_xor_sync(mask,value.v,h,width);
            value.d+=__shfl_xor_sync(mask,value.d,h,width);
        }
    }
    return value;
}

// ---- Kernel 2: Stage-1 Projections + Invariants + Trunk/Expert/Head MLP + Packet Emitter Forward ----
#include "mirap.cuh"
} // namespace loup_f_g1

#include "facto.cuh"

namespace loup_f_g1 {
static_assert(sizeof(LoupFConfig)==2648 && offsetof(LoupFConfig,f4)==2640 && offsetof(LoupFConfig,facto_s)==2632);
inline LoupFConfig LoupFConfig::f4_config(const Vocab& v,int variant) {
    LoupFConfig c{};
    c.S=v.S; c.n_heads=v.n_heads;
    // Keep the signed anchor metadata intact. Cavity uses all four degrees
    // for every species, irrespective of legacy per-element truncations.
    for (int i=0;i<v.S;++i) { c.sp_z[i]=v.sp_z[i]; c.sp_lmax[i]=v.sp_lmax[i]; }
    c.f4=variant; c.f4tag=f4_revision+variant; c.s1_kind=8;
    c.p_dim=0; c.sw_mode=SW_NONE; c.zbl_on=4; c.basis_r2=0;
    c.rc1=c.rc2=6; c.rc_tail=0; c.H1=128; c.H_exp=0; c.k2=2;
    c.finalize_layout();
    return c;
}
inline void LoupFConfig::finalize_f4() {
    CG=1; R0=R1=R2=8; R3=R4=1; RTOT=26;
    OFF1=110; OFF2=134; OFF3=60; OFF4=174; M1=183;
    K1=K2=K3=K4=0; D_in1=128;
    n0=has_q=n_tm=0; n_pairs=S*(S+1)/2;
    off={}; off.total=loup_f::f4::Layout::make(f4_plan()).total;
}
inline bool LoupFConfig::valid_f4() const {
    return f4>=1 && f4<=8 && f4tag==f4_revision+f4 && !facto_s && !mirap() &&
        s1_kind==8 && !s1_regime && !p_dim && !sw_mode && !coll_on && !tail_k && !basis_r2 &&
        zbl_on==4 && rc1==6 && rc2==6 && !rc_tail && !warp1 && !warp2 && scale==1 &&
        H1==128 && !H_exp && k2==2 && !freeze_s1 && !private_width && !overlap_bank &&
        !extra_gaunt && !pair_context && !message_pass && !refine && !ordered && !chemical_mix &&
        cutoff_order==2 && !invariant_compression && !tensor_norm && !relay && !tensor_rank &&
        !shell_phase && !site_rank && !rotate_channels && !spline_knots && !packet_gates &&
        spline_degree==3 && !matrix_depth && !bond_joint && !scalar_joint && !site_joint &&
        !angular_transport && !ace_backbone && !ace_high;
}
inline LoupFConfig LoupFConfig::facto_config(const Vocab& v) {
    LoupFConfig c{};
    c.S=v.S; c.n_heads=v.n_heads;
    for (int i=0;i<v.S;++i) { c.sp_z[i]=v.sp_z[i]; c.sp_lmax[i]=4; }
    c.facto_s=1; c.s1_kind=7; c.s1_regime=0;
    c.p_dim=0; c.sw_mode=SW_NONE; c.zbl_on=4; c.basis_r2=0;
    c.rc1=c.rc2=6; c.rc_tail=0; c.H1=384; c.H_exp=0; c.k2=2;
    c.finalize_layout();
    return c;
}
inline void LoupFConfig::finalize_facto() {
    CG=1; R0=384; R1=128; R2=64; R3=32; R4=16; RTOT=624;
    OFF1=0; OFF2=384; OFF3=704; OFF4=928; M1=1072;
    K1=K2=K3=K4=0; D_in1=31;
    n0=has_q=n_tm=0; n_pairs=S*(S+1)/2;
    off={}; off.total=loup_f::facto::Layout(S,n_heads).total;
}
inline bool LoupFConfig::valid_facto() const {
    return facto_s==1 && !mirap() && s1_kind==7 && !s1_regime && !p_dim && !sw_mode &&
        !coll_on && !tail_k && !basis_r2 && zbl_on==4 && rc1==6 && rc2==6 &&
        !rc_tail && !warp1 && !warp2 && scale==1 && H1==384 && !H_exp && k2==2 &&
        !freeze_s1 && !private_width && !overlap_bank && !extra_gaunt && !pair_context &&
        !message_pass && !refine && !ordered && !chemical_mix && cutoff_order==2 &&
        !invariant_compression && !tensor_norm && !relay && !tensor_rank && !shell_phase &&
        !site_rank && !rotate_channels && !spline_knots && !packet_gates && spline_degree==3 &&
        !matrix_depth && !bond_joint && !scalar_joint && !site_joint && !angular_transport &&
        !ace_backbone && !ace_high;
}
#include "radial.cuh"
#include "message.cuh"
#include "refine.cuh"
#include "relay.cuh"
#include "pooled.cuh"
#include "compact.cuh"
#include "angular.cuh"
} // namespace loup_f_g1
#include "f4.cuh"
namespace loup_f_g1 {

// Split S1-B sites distribute independent outputs over warp lanes. Each
// projection, invariant and dense dot retains its serial summation order.

template <typename Num, class Shape, int J=16>
struct SiteTape {
    using T=Shape;
    Num in[T::D], h[T::H], dh[T::pitch], bar[T::H], y[J], dy[J];
    Num projection[T::P], packet_grad[T::O], g0[T::scalar];
    Num gate[3], raw[11], inv_norm;
};

#include "site_joint.cuh"
#include "ace.cuh"
#include "ace_high.cuh"
#include "ace_mix.cuh"

inline bool warp_site_shape(const LoupFConfig& c) {
    if (c.wide()) return c.valid_wide();
    return c.s1_kind == 1 && (c.p_dim == 14 || c.p_dim == 0) && (c.K1 == 4 || c.K1 == 5) &&
           c.K2 == 4 && c.K3 == 3 && c.K4 == 2 && c.H1 == 64 &&
           (c.H_exp == 16 || (!c.private_width && !c.overlap_bank &&
               (c.H_exp == 32 || (c.H_exp == 160 && c.K1 == 5 && !c.extra_gaunt))));
}

// One dispatch for allocation, training (including dual numbers) and MD.
template<typename Num, class Launch>
inline void dispatch_site_tape(const LoupFConfig& c, void* mem, Launch launch) {
    auto select = [&](auto* narrow,auto* wide) {
        if (c.H_exp == 32) launch(wide);
        else launch(narrow);
    };
    if (c.s1_kind==5)
        launch(static_cast<SiteTape<Num,SiteF>*>(mem));
    else if (c.s1_kind==4)
        launch(static_cast<SiteTape<Num,SiteE>*>(mem));
    else if (c.s1_kind==3)
        launch(static_cast<SiteTape<Num,SiteD>*>(mem));
    else if (c.H_exp == 160)
        launch(static_cast<SiteTape<Num,SiteShape<5>,160>*>(mem));
    else if (c.extra_gaunt)
        select(static_cast<SiteTape<Num,SiteShape<5,true>>*>(mem),static_cast<SiteTape<Num,SiteShape<5,true>,32>*>(mem));
    else if (c.K1 == 4)
        select(static_cast<SiteTape<Num,SiteShape<4>>*>(mem),static_cast<SiteTape<Num,SiteShape<4>,32>*>(mem));
    else
        select(static_cast<SiteTape<Num,SiteShape<5>>*>(mem),static_cast<SiteTape<Num,SiteShape<5>,32>*>(mem));
}

// The 4 groups have static radial count R, projection width K and 2L+1
// components. Each lane owns one projected value (or one input in reverse).
template <int L, int R, int K, bool Reverse, typename Num>
__device__ __forceinline__ void site_group(int lane, int lmax, int off, int sp, const float* P,
                                           const Num* G, Num* proj, Num* dG, float* gP) {
    constexpr int M = 2*L + 1;
    const int base = off + sp*R*K;
    if constexpr (!Reverse) {
        #pragma unroll
        for (int j=lane;j<M*K;j+=32) {
            const int m = j/K, k = j%K;
            Num v(0.f);
            if (lmax >= L)
                for (int r = 0; r < R; ++r) v += G[r*M + m] * P[base + r*K + k];
            proj[j] = v;
        }
    } else {
        #pragma unroll
        for (int j=lane;j<R*M;j+=32) {
            const int r = j/M, m = j%M;
            Num v(0.f);
            if (lmax >= L) {
                for (int k = 0; k < K; ++k) {
                    Num dp = proj[m*K + k];
                    v += dp * P[base + r*K + k];
                    if (gP) atomic_add_pgrad(gP + base + r*K + k, dp * G[j]);
                }
            }
            dG[j] = v;
        }
    }
}

// Smooth signed square-root tails on standardized invariants. This map
// leaves the origin's slope at one and has no hard saturation. Both the
// native MD warp and generic mixed-derivative trainer use the same tape:
// x = y sqrt(1 + (c y / 2)^2), so dy/dx needs only the stored output y.
template<class Num>
__device__ __forceinline__ Num site_input(const LoupFConfig& c, int k, Num raw) {
    using R = typename ScalarOf<Num>::type;
    Num x = (raw - R(c.mu1[k])) * R(c.istd1[k]);
    if (!c.invariant_compression) return x;
    Num t = x * R(c.invariant_compression);
    return x * num_rsqrt(R(0.5) + R(0.5)*num_sqrt(R(1) + t*t));
}

template<class Num>
__device__ __forceinline__ Num site_input_adj(const LoupFConfig& c, int k, Num y, Num adj) {
    using R = typename ScalarOf<Num>::type;
    if (c.invariant_compression) {
        Num u = y * R(0.5*c.invariant_compression);
        Num u2 = u*u;
        adj *= num_sqrt(R(1) + u2) / (R(1) + R(2)*u2);
    }
    return adj * R(c.istd1[k]);
}

// Channel RMS, inspired by FACTO (arXiv:2611.03276), but retain amplitude:
// y=x*sqrt(2/(1+sqrt(1+c*mean(x*x)))). Unlike a normalized direction,
// this is invertible even in a dense cage. x=y*sqrt(1+a*y.y), a=c/(4M).
// Apply the inverse Jacobian to the *sum* of contraction and packet adjoints.
// One lane owns all M components; neither a neighbor pass nor a new tape.
template<bool Reverse, int M, int Stride, typename Num>
__device__ __forceinline__ void site_tensor(typename ScalarOf<Num>::type c, Num* x, Num* adj) {
    using R = typename ScalarOf<Num>::type;
    Num sq(R(0)), dot(R(0));
    #pragma unroll
    for (int m=0; m<M; ++m) {
        const Num u=x[m*Stride];
        sq += u*u;
        if constexpr (Reverse) dot += u*adj[m*Stride];
    }
    const R a=c/R(4*M);
    if constexpr (Reverse) {
        const Num inv=num_rsqrt(R(1)+a*sq);
        const Num scale=(a*dot)/(R(1)+(R(2)*a)*sq);
        #pragma unroll
        for (int m=0; m<M; ++m)
            adj[m*Stride]=inv*(adj[m*Stride]-scale*x[m*Stride]);
    } else {
        const Num inv=num_rsqrt(R(.5)+R(.5)*num_sqrt(R(1)+(R(4)*a)*sq));
        #pragma unroll
        for (int m=0; m<M; ++m) x[m*Stride]*=inv;
    }
}

template<bool Reverse, class T, typename Num>
__device__ __forceinline__ void warp_tensor(int lane, float c, Num* x, Num* adj) {
    constexpr int K=T::vectors;
    if (lane<K) site_tensor<Reverse,3,K>(c,x+lane,adj+lane);
    else if (lane<K+4) {
        int j=T::Q+lane-K;
        site_tensor<Reverse,5,4>(c,x+j,adj+j);
    } else if (lane<K+7) {
        int j=T::O+lane-K-4;
        site_tensor<Reverse,7,3>(c,x+j,adj+j);
    } else if (lane<K+9) {
        int j=T::H4+lane-K-7;
        site_tensor<Reverse,9,2>(c,x+j,adj+j);
    }
    __syncwarp();
}

// V34: learned rotations in multiplicity space, not in physical space.
// Each of the 9 disjoint channel pairs shares one angle over all m.
// t = tan(angle) = g.W / sqrt(1+g.g), g = the ten raw scalar densities.
// Both the Gram/Gaunt features and the emitted packet see the rotation.
template<class Num>
__device__ __forceinline__ Num rotor_norm(const Num* g) {
    Num n(1);
    #pragma unroll
    for (int k=0;k<EdgeS1D::R0;++k) n+=g[k]*g[k];
    return num_rsqrt(n);
}

template<class Num>
__device__ __forceinline__ Num rotor_tangent(const Num* g, Num inv,
                                             const typename ScalarOf<Num>::type* w) {
    Num t(0);
    #pragma unroll
    for (int k=0;k<EdgeS1D::R0;++k) t+=g[k]*w[k*LoupFConfig::planes];
    return inv*t;
}

// Reverse takes the stored *outputs*: dL/dangle = u*bar(v)-v*bar(u).
// No reconstruction, saved trig functions or extra global tape.
template<bool Reverse,class Num>
__device__ __forceinline__ Num rotor_plane(Num t,Num* y,Num* dy,int m,int stride,int gap) {
    Num c=num_rsqrt(Num(1)+t*t),s=t*c,d(0);
    for (int i=0;i<m;++i) {
        const int a=stride*i,b=a+gap;
        const Num u=y[a],v=y[b];
        if constexpr (Reverse) {
            Num du=dy[a],dv=dy[b];
            d+=u*dv-v*du;
            dy[a]=c*du+s*dv;
            dy[b]=c*dv-s*du;
        } else {
            y[a]=c*u-s*v;
            y[b]=c*v+s*u;
        }
    }
    return d*c*c;
}

template<class Num>
__device__ __forceinline__ Num rotor_adjoint(
    Num x,Num inv,const Num* t,const Num* dt,
    const typename ScalarOf<Num>::type* w,typename ScalarOf<Num>::type* dw) {
    Num a(0);
    #pragma unroll
    for (int j=0;j<LoupFConfig::planes;++j) {
        a+=(w[j]-x*t[j])*dt[j];
        if (dw) atomic_add_pgrad(dw+j,x*dt[j]);
    }
    return a*inv;
}

template<bool Reverse,class Num>
__device__ __forceinline__ void warp_rotate(int lane,const Num* g,const float* w,
                                            Num* y,Num* dy,Num* din,float* dw) {
    // At reverse entry the invariant reduction is finished. Only the ten
    // scalar adjoints in din are live; reuse the rest for the angle pullback.
    constexpr int R=EdgeS1D::R0;
    Num* t=din+R;
    Num* dt=t+LoupFConfig::planes;
    if (lane<R) {
        const Num inv=rotor_norm(g);
        if (lane<LoupFConfig::planes) {
            int m=lane<3 ? 3 : lane<6 ? 5 : lane<8 ? 7 : 9;
            int width=lane<6 ? 6 : lane<8 ? 4 : 2;
            int idx=lane<3 ? lane : lane<6 ? SiteD::Q+lane-3 :
                    lane<8 ? SiteD::O+lane-6 : SiteD::H4;
            Num a=rotor_tangent(g,inv,w+lane);
            Num da=rotor_plane<Reverse>(a,y+idx,dy+idx,m,width,width/2);
            if constexpr (Reverse) { t[lane]=a; dt[lane]=da; }
        }
        if constexpr (Reverse) {
            __syncwarp((1u<<R)-1);
            const int k=lane*LoupFConfig::planes;
            din[lane]+=rotor_adjoint(g[lane]*inv,inv,t,dt,w+k,dw ? dw+k : nullptr);
        }
    }
    __syncwarp();
}

template<typename Num, bool Reverse, class T, int J>
__global__ void k_g1_site_features(LoupFConfig cfg, int N, const int* __restrict__ atom_sp,
                                   const float* __restrict__ P, const Num* __restrict__ G,
                                   SiteTape<Num,T,J>* __restrict__ tape, Num* raw, bool raw_only,
                                   Num* dG, float* gP) {
    constexpr int K=T::vectors;
    const auto& terms = d_site_terms<T>;
    const int i = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (i >= N) return;
    extern __shared__ float sh_site[];
    Num* proj = reinterpret_cast<Num*>(sh_site) + (threadIdx.x >> 5)*(2*T::P + T::D);
    Num* adj = proj + T::P;
    Num* din = adj + T::P;
    auto& t = tape[i];
    const int sp = atom_sp[i], lmax = cfg.sp_lmax[sp];
    using L=typename T::Layout;
    const Num* g = G + size_t(i)*L::M1;
    auto project = [&](Num* v, Num* dg) {
        site_group<1,L::R1,K,Reverse>(lane,lmax,cfg.off.Pv1,sp,P,g+L::OFF1,v,dg+L::OFF1,gP);
        site_group<2,L::R2,T::nq,Reverse>(lane,lmax,cfg.off.Pq1,sp,P,g+L::OFF2,v+T::Q,dg+L::OFF2,gP);
        site_group<3,L::R3,T::no,Reverse>(lane,lmax,cfg.off.Po1,sp,P,g+L::OFF3,v+T::O,dg+L::OFF3,gP);
        site_group<4,2,2,Reverse>(lane,lmax,cfg.off.Ph1,sp,P,g+L::OFF4,v+T::H4,dg+L::OFF4,gP);
    };
    if constexpr (!Reverse) {
        project(proj, proj); // dg unused
        __syncwarp();
        if constexpr (std::is_same_v<T,SiteD>)
            if (cfg.rotate_channels)
                warp_rotate<false>(lane,g,P+cfg.rotor_offset(sp),proj,adj,din,nullptr);
        if (cfg.tensor_norm) warp_tensor<false,T>(lane,float(cfg.tensor_norm),proj,adj);
        if (cfg.refine) {
            if (lane < 4)
                refine_channel<false,K,4>(P+cfg.refine_offset(sp)+2*lane,proj+lane,proj+T::Q+lane);
            __syncwarp();
        }
        if (!raw_only)
            for (int j = lane; j < T::P; j += 32) t.projection[j] = proj[j];
        for (int j = lane; j < T::D; j += 32) {
            Num v = j < T::scalar ? g[j] : Num(0.f);
            for (int e = terms.offset[j]; e < terms.offset[j+1]; ++e) {
                auto p = terms.entries[e];
                if (p.degree > lmax) break;
                if (j < T::cubic) v += proj[p.x] * proj[p.y];
                else v += p.weight * proj[p.x] * proj[p.y] * proj[p.z];
            }
            if (raw) raw[size_t(i)*T::D + j] = v;
            if (!raw_only) t.in[j] = site_input(cfg,j,v);
        }
    } else {
        for (int j = lane; j < T::P; j += 32) proj[j] = t.projection[j];
        for (int j = lane; j < T::D; j += 32) din[j] = t.dh[j];
        __syncwarp();
        for (int j = lane; j < T::P; j += 32) {
            Num v = cfg.p_dim && j < T::O ? t.packet_grad[j] : Num(0.f);
            for (int e = terms.offset[T::D+j]; e < terms.offset[T::D+j+1]; ++e) {
                auto p = terms.entries[e];
                // Gram for this degree precedes Gaunt terms in nondecreasing degree.
                if (p.degree > lmax) break;
                if (p.x < T::cubic) v += din[p.x] * proj[p.y];
                else v += din[p.x] * p.weight * proj[p.y] * proj[p.z];
            }
            adj[j] = v;
        }
        __syncwarp();
        Num* dg = dG + size_t(i)*L::M1;
        if constexpr (std::is_same_v<T,SiteD>) {
            if (cfg.rotate_channels) {
                const int r=cfg.rotor_offset(sp);
                warp_rotate<true>(lane,g,P+r,proj,adj,din,gP ? gP+r : nullptr);
            }
        }
        if (cfg.tensor_norm) warp_tensor<true,T>(lane,float(cfg.tensor_norm),proj,adj);
        if (cfg.refine) {
            // Recompute only the two linear projections. The invariant and
            // packet pullbacks above both consume their refined values.
            site_group<1,5,K,false>(lane,lmax,cfg.off.Pv1,sp,P,g+6,proj,proj,nullptr);
            site_group<2,4,4,false>(lane,lmax,cfg.off.Pq1,sp,P,g+21,proj+T::Q,proj,nullptr);
            __syncwarp();
            if (lane < 4) {
                int off = cfg.refine_offset(sp)+2*lane;
                refine_channel<true,K,4>(P+off,proj+lane,proj+T::Q+lane,
                                         adj+lane,adj+T::Q+lane,gP ? gP+off : nullptr);
            }
            __syncwarp();
        }
        if (lane < T::scalar) dg[lane] = (cfg.p_dim ? t.g0[lane] : Num(0.f)) + din[lane];
        project(adj, dg);
    }
}

template<bool Reverse, typename Num>
__device__ __forceinline__ void generic_tensor(
    const LoupFConfig& cfg, Num V[][G1_VQ_STRIDE], Num Q[][G1_VQ_STRIDE], Num O[][6], Num H[][4],
    Num dV[][G1_VQ_STRIDE], Num dQ[][G1_VQ_STRIDE], Num dO[][6], Num dH[][4]) {
    const auto c=typename ScalarOf<Num>::type(cfg.tensor_norm);
    for (int k=0;k<cfg.K1;++k) site_tensor<Reverse,3,G1_VQ_STRIDE>(c,&V[0][k],&dV[0][k]);
    for (int k=0;k<cfg.K2;++k) site_tensor<Reverse,5,G1_VQ_STRIDE>(c,&Q[0][k],&dQ[0][k]);
    for (int k=0;k<cfg.K3;++k) site_tensor<Reverse,7,6>(c,&O[0][k],&dO[0][k]);
    for (int k=0;k<cfg.K4;++k) site_tensor<Reverse,9,4>(c,&H[0][k],&dH[0][k]);
}

// Independent scalar layout for the FP64 reference. Octupoles and
// hexadecapoles here have padded row strides, unlike the warp tape.
template<bool Reverse,typename Num>
__device__ inline void generic_rotate(const Num* g,const typename ScalarOf<Num>::type* w,
    Num v[][G1_VQ_STRIDE],Num q[][G1_VQ_STRIDE],Num o[][6],Num h[][4],
    Num dv[][G1_VQ_STRIDE],Num dq[][G1_VQ_STRIDE],Num dO[][6],Num dh[][4],
    Num* dg=nullptr,typename ScalarOf<Num>::type* dw=nullptr) {
    constexpr int J=LoupFConfig::planes;
    Num t[J],dt[J],inv=rotor_norm(g);
    for (int j=0;j<J;++j) t[j]=rotor_tangent(g,inv,w+j);
    for (int k=0;k<3;++k) {
        dt[k]=rotor_plane<Reverse>(t[k],&v[0][k],&dv[0][k],3,G1_VQ_STRIDE,3);
        dt[3+k]=rotor_plane<Reverse>(t[3+k],&q[0][k],&dq[0][k],5,G1_VQ_STRIDE,3);
    }
    for (int k=0;k<2;++k)
        dt[6+k]=rotor_plane<Reverse>(t[6+k],&o[0][k],&dO[0][k],7,6,2);
    dt[8]=rotor_plane<Reverse>(t[8],&h[0][0],&dh[0][0],9,4,1);
    if constexpr (Reverse)
        for (int k=0;k<EdgeS1D::R0;++k)
            dg[k]+=rotor_adjoint(g[k]*inv,inv,t,dt,w+k*J,dw ? dw+k*J : nullptr);
}

template <typename Num>
__device__ __forceinline__ void site_project(
    const LoupFConfig& cfg, int sp, int lmax, const typename ScalarOf<Num>::type* P,
    const Num* g1, Num V1[][G1_VQ_STRIDE], Num Q1[][G1_VQ_STRIDE], Num O1[][6], Num H4[][4])
{
    using Real = typename ScalarOf<Num>::type;
    const Real* Pv = P + cfg.off.Pv1 + (size_t)sp * (cfg.R1 * cfg.CG) * cfg.K1;
    for (int d = 0; d < 3; ++d)
        for (int k = 0; k < cfg.K1; ++k) {
            Num s(Real(0));
            for (int r = 0; r < cfg.R1; ++r)
                for (int c = 0; c < cfg.CG; ++c)
                    s += g1[(cfg.OFF1 + 3*r + d) * cfg.CG + c] * Pv[(r * cfg.CG + c) * cfg.K1 + k];
            V1[d][k] = s;
        }
    const Real* Pq = P + cfg.off.Pq1 + (size_t)sp * (cfg.R2 * cfg.CG) * cfg.K2;
    for (int m = 0; m < 5; ++m)
        for (int k = 0; k < cfg.K2; ++k) {
            Num s(Real(0));
            for (int r = 0; r < cfg.R2; ++r)
                for (int c = 0; c < cfg.CG; ++c)
                    s += g1[(cfg.OFF2 + 5*r + m) * cfg.CG + c] * Pq[(r * cfg.CG + c) * cfg.K2 + k];
            Q1[m][k] = s;
        }
    for (int m = 0; m < 7; ++m) for (int k = 0; k < cfg.K3; ++k) O1[m][k] = Num(Real(0));
    if (lmax >= 3) {
        const Real* Po = P + cfg.off.Po1 + (size_t)sp * (cfg.R3 * cfg.CG) * cfg.K3;
        for (int m = 0; m < 7; ++m)
            for (int k = 0; k < cfg.K3; ++k) {
                Num s(Real(0));
                for (int r = 0; r < cfg.R3; ++r)
                    for (int c = 0; c < cfg.CG; ++c)
                        s += g1[(cfg.OFF3 + 7*r + m) * cfg.CG + c] * Po[(r * cfg.CG + c) * cfg.K3 + k];
                O1[m][k] = s;
            }
    }
    for (int m = 0; m < 9; ++m) for (int k = 0; k < cfg.K4; ++k) H4[m][k] = Num(Real(0));
    if (lmax >= 4) {
        const Real* Ph = P + cfg.off.Ph1 + (size_t)sp * (cfg.R4 * cfg.CG) * cfg.K4;
        for (int m = 0; m < 9; ++m)
            for (int k = 0; k < cfg.K4; ++k) {
                Num s(Real(0));
                for (int r = 0; r < cfg.R4; ++r)
                    for (int c = 0; c < cfg.CG; ++c)
                        s += g1[(cfg.OFF4 + 9*r + m) * cfg.CG + c] * Ph[(r * cfg.CG + c) * cfg.K4 + k];
                H4[m][k] = s;
            }
    }
    if (cfg.rotate_channels)
        generic_rotate<false>(g1,P+cfg.rotor_offset(sp),V1,Q1,O1,H4,V1,Q1,O1,H4);
}

template <typename Num>
__device__ __forceinline__ void site_invariants(
    const LoupFConfig& cfg, int lmax, const Num* g1, const Num V1[][G1_VQ_STRIDE], const Num Q1[][G1_VQ_STRIDE],
    const Num O1[][6], const Num H4[][4], Num* in1)
{
    using Real = typename ScalarOf<Num>::type;
    int p = 0;
    for (int r = 0; r < cfg.R0; ++r)
        for (int c = 0; c < cfg.CG; ++c) in1[p++] = g1[r * cfg.CG + c];
    // V38 uses connected four-copy blocks for vectors and quadrupoles.
    for (int a = 0; a < cfg.K1; ++a)
        for (int b = a; b < cfg.K1; ++b) {
            if (!gram_pair(cfg.K1,a,b)) continue;
            Num s(Real(0)); for (int d = 0; d < 3; ++d) s += V1[d][a] * V1[d][b];
            in1[p++] = s;
        }
    for (int a = 0; a < cfg.K2; ++a)
        for (int b = a; b < cfg.K2; ++b) {
            if (!gram_pair(cfg.K2,a,b)) continue;
            Num s(Real(0)); for (int m = 0; m < 5; ++m) s += Q1[m][a] * Q1[m][b];
            in1[p++] = s;
        }
    for (int a = 0; a < cfg.K3; ++a)
        for (int b = a; b < cfg.K3; ++b) {
            Num s(Real(0));
            if (lmax >= 3) for (int m = 0; m < 7; ++m) s += O1[m][a] * O1[m][b];
            in1[p++] = s;
        }
    for (int a = 0; a < cfg.K4; ++a)
        for (int b = a; b < cfg.K4; ++b) {
            Num s(Real(0));
            if (lmax >= 4) for (int m = 0; m < 9; ++m) s += H4[m][a] * H4[m][b];
            in1[p++] = s;
        }
    // nu3: seven angular couplings, with optional extra radial combinations
    auto gaunt3 = [](int cnt, const int* idx, const double* val,
                     const auto& A, int ka, const auto& B, int kb, const auto& C, int kc) -> Num {
        Num s(Real(0));
        for (int g = 0; g < cnt; ++g) {
            int id = idx[g], m1 = id & 255, m2 = (id >> 8) & 255, m3 = id >> 16;
            s += Real(val[g]) * A[m1][ka] * B[m2][kb] * C[m3][kc];
        }
        return s;
    };
    const int v1b = (cfg.K1 > 1) ? 1 : 0, q1b = (cfg.K2 > 1) ? 1 : 0;
    const int o1b = (cfg.K3 > 1) ? 1 : 0, h1b = (cfg.K4 > 1) ? 1 : 0;
    in1[p++] = gaunt3(d_G1_GAUNT.n112, d_G1_GAUNT.idx112, d_G1_GAUNT.val112, V1, 0,   V1, 0,   Q1, 0);
    in1[p++] = gaunt3(d_G1_GAUNT.n112, d_G1_GAUNT.idx112, d_G1_GAUNT.val112, V1, v1b, V1, v1b, Q1, q1b);
    in1[p++] = gaunt3(d_G1_GAUNT.n112, d_G1_GAUNT.idx112, d_G1_GAUNT.val112, V1, 0,   V1, v1b, Q1, 0);
    in1[p++] = gaunt3(d_G1_GAUNT.n222, d_G1_GAUNT.idx222, d_G1_GAUNT.val222, Q1, 0,   Q1, 0,   Q1, 0);
    in1[p++] = gaunt3(d_G1_GAUNT.n222, d_G1_GAUNT.idx222, d_G1_GAUNT.val222, Q1, q1b, Q1, q1b, Q1, q1b);
    if (cfg.extra_gaunt) cross_radial_triples(
        [&](int a,int b,int c) {
            in1[p++] = gaunt3(d_G1_GAUNT.n112,d_G1_GAUNT.idx112,d_G1_GAUNT.val112,V1,a,V1,b,Q1,c);
        },
        [&](int a,int b,int c) {
            in1[p++] = gaunt3(d_G1_GAUNT.n222,d_G1_GAUNT.idx222,d_G1_GAUNT.val222,Q1,a,Q1,b,Q1,c);
        });
    in1[p++] = (lmax >= 3) ? gaunt3(d_G1_GAUNT.n123, d_G1_GAUNT.idx123, d_G1_GAUNT.val123, V1, 0,   Q1, 0,   O1, 0)   : Num(Real(0));
    in1[p++] = (lmax >= 3) ? gaunt3(d_G1_GAUNT.n123, d_G1_GAUNT.idx123, d_G1_GAUNT.val123, V1, v1b, Q1, q1b, O1, o1b) : Num(Real(0));
    in1[p++] = (lmax >= 3) ? gaunt3(d_G1_GAUNT.n233, d_G1_GAUNT.idx233, d_G1_GAUNT.val233, Q1, 0,   O1, 0,   O1, 0)   : Num(Real(0));
    in1[p++] = (lmax >= 3) ? gaunt3(d_G1_GAUNT.n233, d_G1_GAUNT.idx233, d_G1_GAUNT.val233, Q1, q1b, O1, o1b, O1, o1b) : Num(Real(0));
    in1[p++] = (lmax >= 4) ? gaunt3(d_G1_GAUNT.n134, d_G1_GAUNT.idx134, d_G1_GAUNT.val134, V1, 0,   O1, 0,   H4, 0)   : Num(Real(0));
    in1[p++] = (lmax >= 4) ? gaunt3(d_G1_GAUNT.n134, d_G1_GAUNT.idx134, d_G1_GAUNT.val134, V1, v1b, O1, o1b, H4, h1b) : Num(Real(0));
    in1[p++] = (lmax >= 4) ? gaunt3(d_G1_GAUNT.n224, d_G1_GAUNT.idx224, d_G1_GAUNT.val224, Q1, 0,   Q1, 0,   H4, 0)   : Num(Real(0));
    in1[p++] = (lmax >= 4) ? gaunt3(d_G1_GAUNT.n224, d_G1_GAUNT.idx224, d_G1_GAUNT.val224, Q1, q1b, Q1, q1b, H4, h1b) : Num(Real(0));
    in1[p++] = (lmax >= 4) ? gaunt3(d_G1_GAUNT.n334, d_G1_GAUNT.idx334, d_G1_GAUNT.val334, O1, 0,   O1, 0,   H4, 0)   : Num(Real(0));
    in1[p++] = (lmax >= 4) ? gaunt3(d_G1_GAUNT.n334, d_G1_GAUNT.idx334, d_G1_GAUNT.val334, O1, o1b, O1, o1b, H4, h1b) : Num(Real(0));

}

template <typename Num>
__device__ __forceinline__ void site_hidden(
    const LoupFConfig& cfg, int sp, const typename ScalarOf<Num>::type* P,
    const Num* in1, Num* h1, Num* dh1)
{
    const auto* b1 = P + cfg.off.b1 + sp * cfg.H1;
    for (int h = 0; h < cfg.H1; ++h) {
        Num acc(b1[h]);
        for (int k = 0; k < cfg.D_in1; ++k) acc += in1[k] * cfg.site_weight(P,sp,k,h);
        Num dy;
        num_silu_and_der(acc, h1[h], dy);
        if (dh1) dh1[h] = dy;
    }
}

// Native MD appends two immutable reverse views after the checkpoint parameters:
// W1[w1_width][H] (D columns used) and W_exp[S][J][H]. Align each row to a cache line.
__host__ __device__ constexpr int site_reverse_offset(int total) {
    return (total + 31) & ~31;
}

// Train the low-rank contraction in factorized form, never materializing
// a species x D x H gradient. Each R-lane group traverses a stripe of rows.
template<int M,int R,class Num>
__device__ __forceinline__ void site_rank_project(const Num* x,const float* w,Num* y,int lane) {
    static_assert(R==8 || R==16 || R==32);
    Num v(0.f);
    #pragma unroll 4
    for (int k=lane/R;k<M;k+=32/R) v+=x[k]*w[R*k+lane%R];
    #pragma unroll
    for (int d=16;d>=R;d/=2) {
        if constexpr (std::is_same_v<Num,float>) v+=__shfl_xor_sync(0xffffffff,v,d);
        else {
            v.v+=__shfl_xor_sync(0xffffffff,v.v,d);
            v.d+=__shfl_xor_sync(0xffffffff,v.d,d);
        }
    }
    if (lane<R) y[lane]=v;
    __syncwarp();
}

// One warp per site, two hidden coordinates per lane. No horizontal reduction.
// Writes to tape are consumed by other lanes only after the warp barrier.
template <typename Num, bool Reverse, class T, bool PackedReverse = false, int Private = 0,
          bool Bank = false, bool Compiled = false, int R = 0, int J>
__global__ void k_g1_site_dense(
    LoupFConfig cfg, int N, const int* __restrict__ atom_sp, const int* __restrict__ atom_fr,
    const typename ScalarOf<Num>::type* __restrict__ P, SiteTape<Num,T,J>* __restrict__ tape,
    const Num* __restrict__ hat_E_fr, typename ScalarOf<Num>::type* __restrict__ gP,
    const int* __restrict__ active = nullptr,
    const typename ScalarOf<Num>::type* __restrict__ packed = nullptr)
{
    using Real = typename ScalarOf<Num>::type;
    constexpr int H = T::H, D = T::D;
    static_assert(J == 16 || J == 32 || J == 160);
    constexpr int stripes = (J + 31) / 32;
    const int i = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (i >= N) return;
    auto& t = tape[i];
    const int sp = atom_sp[i];
    static_assert(!PackedReverse || Reverse);
    constexpr int pitch=T::pitch;
    constexpr int shared = H - Private;
    static_assert(Private == 0 || Private == 16);
    static_assert(!(Bank && (Private || Compiled || PackedReverse)) && !(Compiled && Private));
    const Real* W = P + (PackedReverse ? site_reverse_offset(cfg.off.total) : cfg.off.W1);
    const Real* Wexp = (PackedReverse ? W + (Compiled ? 0 : (H+(cfg.S-1)*Private)*pitch)
                                      : P + cfg.off.W_exp) + sp * H * J;
    if constexpr (Compiled) W = packed + active[i]*H*(PackedReverse ? pitch : D);
    const unsigned mask = Bank ? cfg.route[sp] : 0;
    constexpr bool direct = R==H;
    constexpr bool factored = R>0 && !direct;
    extern __shared__ double sh_rank[];
    Num* latent = reinterpret_cast<Num*>(sh_rank)+(threadIdx.x/32)*(factored ? 2*R : 0);
    static_assert(!R || (T::rank_eligible && !Compiled && !PackedReverse));
    if constexpr (factored) {
        if (!Reverse || gP) site_rank_project<D,R>(t.in,P+cfg.site_A(sp),latent,lane);
    }
    // The active lanes stay in the same order for every consumer of h. Species
    // selects a block of input columns, never a queue or a geometry-dependent mask.
    auto weight = [&](int k, int h) {
        if constexpr (Bank) return W[(((mask >> (h/8)) & 1)*D+k)*H+h];
        if constexpr (direct) return W[k*H+h]+W[((1+sp)*D+k)*H+h];
        if constexpr (PackedReverse)
            return W[(h + (h < shared ? 0 : sp*Private))*pitch + k];
        if (h < shared) return W[k*shared+h];
        return W[(shared+sp*Private)*D + k*Private + h-shared];
    };
    if constexpr (!Reverse) {
        const Real* b = P + cfg.off.b1 + sp * H;
        Num a(b[lane]), c(b[lane + 32]);
        #pragma unroll 5
        for (int k = 0; k < D; ++k) {
            a += t.in[k] * weight(k,lane);
            c += t.in[k] * weight(k,lane+32);
        }
        if constexpr (factored) {
            const Real* B=P+cfg.site_B(sp)+R*lane;
            #pragma unroll
            for (int r=0;r<R;++r) {
                a+=latent[r]*B[r];
                c+=latent[r]*B[r+32*R];
            }
        }
        num_silu_and_der(a, t.h[lane], t.dh[lane]);
        num_silu_and_der(c, t.h[lane+32], t.dh[lane+32]);
        __syncwarp();
        if (lane < J) {
            // One warp still visits exactly one Z. Reuse each shared hidden
            // value across contiguous 32-column stripes of the active block.
            Num e[stripes];
            #pragma unroll
            for (int s = 0; s < stripes; ++s) e[s] = Num(P[cfg.off.b_exp + sp*J + lane + 32*s]);
            #pragma unroll 8
            for (int h = 0; h < H; ++h) {
                const Num x = t.h[h];
                #pragma unroll
                for (int s = 0; s < stripes; ++s) e[s] += x * Wexp[h*J + lane + 32*s];
            }
            #pragma unroll
            for (int s = 0; s < stripes; ++s)
                num_silu_and_der(e[s], t.y[lane + 32*s], t.dy[lane + 32*s]);
        }
    } else {
        #pragma unroll
        for (int k = lane; k < J; k += 32) {
            const int j = sp * J + k;
            const Num hE = Real(cfg.scale) * hat_E_fr[atom_fr[i]];
            const Num dp = hE * P[cfg.off.u_exp + j] * t.dy[k];
            if (gP) {
                atomic_add_pgrad(gP + cfg.off.u_exp + j, hE * t.y[k]);
                atomic_add_pgrad(gP + cfg.off.b_exp + j, dp);
            }
            t.dy[k] = dp;
        }
        __syncwarp();
        if constexpr (J > 32 && !PackedReverse) {
            // Training has row-major weights. Fuse dW and the hidden VJP
            // rather than rereading the wide block down strided columns.
            Num dp[stripes];
            #pragma unroll
            for (int s = 0; s < stripes; ++s) dp[s] = t.dy[lane + 32*s];
            #pragma unroll 2
            for (int h = 0; h < H; ++h) {
                Num sum(0.f);
                #pragma unroll
                for (int s = 0; s < stripes; ++s) {
                    const int j = h*J + lane + 32*s;
                    sum += dp[s] * Wexp[j];
                    if (gP) atomic_add_pgrad(gP + cfg.off.W_exp + sp*H*J + j, dp[s]*t.h[h]);
                }
                #pragma unroll
                for (int d = 16; d; d >>= 1) {
                    if constexpr (std::is_same_v<Num,float>)
                        sum += __shfl_down_sync(0xffffffff, sum, d);
                    else {
                        sum.v += __shfl_down_sync(0xffffffff, sum.v, d);
                        sum.d += __shfl_down_sync(0xffffffff, sum.d, d);
                    }
                }
                if (!lane) {
                    t.bar[h] = (t.bar[h] + sum) * t.dh[h];
                    if (gP) atomic_add_pgrad(gP + cfg.off.b1 + sp*H + h, t.bar[h]);
                }
            }
        } else {
            if (gP) {
                // Coalesced expert-weight writes instead of striding by J.
                for (int j = lane; j < H*J; j += 32)
                    atomic_add_pgrad(gP + cfg.off.W_exp + sp*H*J + j, t.dy[j%J] * t.h[j/J]);
            }
            #pragma unroll
            for (int h = lane; h < H; h += 32) {
                Num bar = t.bar[h];
                #pragma unroll 8
                for (int j = 0; j < J; ++j)
                    bar += t.dy[j] * Wexp[PackedReverse ? j * H + h : h * J + j];
                t.bar[h] = bar * t.dh[h];
                if (gP) atomic_add_pgrad(gP + cfg.off.b1 + sp * H + h, t.bar[h]);
            }
        }
        __syncwarp(); // dh is dead; keep in for the segmented weight gradient
        if constexpr (factored) {
            site_rank_project<H,R>(t.bar,P+cfg.site_B(sp),latent+R,lane);
            if (gP) {
                #pragma unroll 4
                for (int j=lane;j<R*H;j+=32)
                    atomic_add_pgrad(gP+cfg.site_B(sp)+j,t.bar[j/R]*latent[j%R]);
                #pragma unroll 4
                for (int j=lane;j<R*D;j+=32)
                    atomic_add_pgrad(gP+cfg.site_A(sp)+j,t.in[j/R]*latent[R+j%R]);
            }
        }
        for (int k = lane; k < D; k += 32) {
            Num a(Real(0));
            #pragma unroll 8
            for (int h = 0; h < H; ++h) a += t.bar[h] * weight(k,h);
            if constexpr (factored) {
                #pragma unroll
                for (int r=0;r<R;++r) a+=latent[R+r]*P[cfg.site_A(sp)+R*k+r];
            }
            // V42 takes the full residual pullback before standardization.
            t.dh[k] = cfg.site_joint ? a : site_input_adj(cfg,k,t.in[k],a);
        }
    }
}

// One warp reduces two W1 rows across up to 16 sites. Only shared columns
// may be pooled across species; scatter the private block to the owning Z.
template<int Private, bool Direct=false, class T, int J>
__global__ void k_g1_site_dW1(int N, const int* species, const SiteTape<Dual<float>,T,J>* tape, float* grad) {
    static_assert(!Direct || Private==0);
    constexpr int shared = 64-Private;
    constexpr int chunk = 16, D = T::D;
    int k = 2*((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    int h = threadIdx.x & 31;
    if (k >= D) return;
    const bool paired = D%2 == 0 || k+1 < D;
    float a = 0, b = 0, c = 0, d = 0;
    int start = blockIdx.y * chunk;
    #pragma unroll 4
    for (int i = start; i < min(start+chunk, N); ++i) {
        const auto& t = tape[i];
        auto x = t.in[k], u = t.bar[h], v = t.bar[h+32];
        const float ax=(u*x).d, cx=paired ? (u*t.in[k+1]).d : 0.f;
        a += ax;
        c += cx;
        if (h+32 < shared) {
            const float bx=(v*x).d, dx=paired ? (v*t.in[k+1]).d : 0.f;
            b += bx;
            d += dx;
            if constexpr (Direct) {
                // Both derivatives are the same outer product. Reduce the
                // common one as usual; scatter the other to the owning Z.
                float* dst=grad+((1+species[i])*D+k)*64+h;
                atomicAdd(dst,ax);
                atomicAdd(dst+32,bx);
                if (paired) {
                    atomicAdd(dst+64,cx);
                    atomicAdd(dst+96,dx);
                }
            }
        } else {
            float* dst = grad + (shared+species[i]*Private)*D + k*Private + (h+32-shared);
            atomicAdd(dst, (v*x).d);
            if (paired) atomicAdd(dst+Private, (v*t.in[k+1]).d);
        }
    }
    float* base = grad + k*shared + h;
    atomicAdd(base, a);
    if (paired) atomicAdd(base+shared, c);
    if (h+32 < shared) {
        atomicAdd(base+32, b);
        if (paired) atomicAdd(base+shared+32, d);
    }
}

// Exact mixed derivative of a tied input column. For calibration keep the
// element contributions separate; during fitting reduce by the frozen mask.
template<bool Probe, class T, int J>
__global__ void k_g1_bank_dW1(LoupFConfig cfg, int N, const int* species,
                               const SiteTape<Dual<float>,T,J>* tape, float* grad) {
    constexpr int D = T::D;
    const int lane = blockIdx.x * blockDim.x + threadIdx.x;
    const int k = lane / 64, h = lane % 64;
    if (k >= D) return;
    float a=0, b=0;
    const int start = blockIdx.y * 16;
    #pragma unroll 4
    for (int i=start; i<min(N,start+16); ++i) {
        const int s=species[i];
        const float g=(tape[i].in[k]*tape[i].bar[h]).d;
        if constexpr (Probe) atomicAdd(grad+(s*D+k)*64+h,g);
        else if (cfg.route[s] & (1u << (h/8))) b+=g;
        else a+=g;
    }
    if constexpr (!Probe) {
        atomicAdd(grad+lane,a);
        atomicAdd(grad+lane+D*64,b);
    }
}

// P14 packet: [3 scalars, 2 gated vectors, gated quadrupole]. The forward
// and reverse share the emitter layout and saved pre-gate projections. Never
// reconstruct a raw projection by dividing by a potentially saturated gate.
template <typename Num, bool Reverse, class T, int J>
__global__ void k_g1_site_packet(
    LoupFConfig cfg, int N, const int* atom_sp, const int* atom_fr, const int* atom_hd,
    const float* P, const Num* G, SiteTape<Num,T,J>* tape, Num* X, Num* w, Num* E,
    const Num* hX, const Num* hw, const Num* hE, float* gP)
{
    constexpr int K=T::vectors;
    const int i = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (i >= N) return;
    auto& t = tape[i];
    const int sp = atom_sp[i], fi = atom_fr[i];
    constexpr int scalar_in=T::H+T::scalar;
    const int xs = cfg.off.W_xs + sp*scalar_in*3, bs = cfg.off.b_xs + sp*3;
    const int xv = cfg.off.W_xv + sp*2*K, xq = cfg.off.W_xq + sp*T::nq;
    const int copies = cfg.gate_copies();
    const int gv = cfg.off.W_gv + sp*128*copies, gq = cfg.off.W_gq + sp*64*copies;
    const int sw = cfg.off.W_sw + sp*64, bswitch = cfg.off.b_sw + sp;
    const int head = cfg.off.u_head + (atom_hd[i]*cfg.S + sp)*64;
    if (!cfg.p_dim) {
        if constexpr (Reverse) {
            const Num de = float(cfg.scale)*hE[fi];
            for (int h=lane; h<64; h+=32) {
                t.bar[h] = de*P[head+h];
                if (gP) atomic_add_pgrad(gP+head+h,de*t.h[h]);
            }
        } else if (E && !lane) {
            Num a(0.f);
            for (int h=0;h<64;++h) a += t.h[h]*P[head+h];
            for (int j=0;j<J;++j) a += P[cfg.off.u_exp+sp*J+j]*t.y[j];
            atomic_add_num(&E[fi],float(cfg.scale)*a);
        }
        return;
    }
    auto* x = X + size_t(i)*16;
    const auto* g = G + size_t(i)*T::Layout::M1;
    extern __shared__ float sh_packet[];
    Num* s = reinterpret_cast<Num*>(sh_packet) + (threadIdx.x >> 5)*cfg.packet_scratch();
    const int ng = 3*copies;
    if constexpr (!Reverse) {
        // Scalars, then 3 or 18 gate logits, switch, optional primal energy.
        const int j = lane-3;
        if (j < ng+int(cfg.sw_mode != 0) || (j == ng+1 && E)) {
            const int start = j < 0 ? xs+lane : j < 2*copies ? gv+j :
                              j < ng ? gq+j-2*copies : j == ng ? sw : head;
            const int stride = j < 0 ? 3 : j < 2*copies ? 2*copies : j < ng ? copies : 1;
            Num a(j < 0 ? P[bs+lane] : j == ng ? P[bswitch] : 0.f);
            #pragma unroll 8
            for (int h = 0; h < 64; ++h) a += t.h[h] * P[start+h*stride];
            if (lane < 3) {
                for (int r = 0; r < T::scalar; ++r) a += g[r] * P[xs+(64+r)*3+lane];
                s[lane] = a;
            } else if (j < ng) {
                // In V36 the future projection adjoint is dead until the reverse.
                s[14+j] = num_tanh(a);
                if (cfg.packet_gates) t.packet_grad[j] = s[14+j];
                else t.gate[j] = s[14+j];
            } else if (j == ng) {
                w[i] = num_sigmoid(a);
            } else {
                for (int j = 0; j < J; ++j) a += P[cfg.off.u_exp + sp*J + j] * t.y[j];
                atomic_add_num(&E[fi], float(cfg.scale)*a);
            }
        }
        if (j == ng && !cfg.sw_mode) w[i] = Num(1.f);
        __syncwarp();
        if (lane < 11) {
            const int b = lane < 6 ? lane/3 : 2;
            const int start = b < 2 ? xv+b*K : xq;
            const int src = b < 2 ? (lane%3)*K : T::Q+(lane-6)*T::nq;
            Num a(0.f);
            if (cfg.packet_gates) {
                #pragma unroll
                for (int k=0;k<6;++k)
                    a += t.projection[src+k] * (P[start+k]*(1.f+s[14+6*b+k]));
                s[3+lane] = a;
            } else {
                for (int k=0;k<(b < 2 ? K : T::nq);++k) a += t.projection[src+k] * P[start+k];
                t.raw[lane] = a;
                s[3+lane] = (1.f+s[14+b])*a;
            }
        }
        __syncwarp();
        Num norm(0.f);
        for (int j = 0; j < 14; ++j) norm += s[j]*s[j];
        const Num inv = num_rsqrt(1.f + norm);
        if (!lane) t.inv_norm = inv;
        if (lane < 16) x[lane] = lane < 14 ? s[lane]*inv : Num(0.f);
    } else {
        const auto* hx = hX + size_t(i)*16;
        Num dot(0.f);
        for (int j = 0; j < 14; ++j) dot += x[j]*hx[j];
        if (lane < 14) s[lane] = (hx[lane] - x[lane]*dot)*t.inv_norm;
        if (cfg.packet_gates && lane < 18) s[14+lane] = t.packet_grad[lane];
        __syncwarp();
        Num dg(0.f);
        if (lane < ng) {
            const int b=lane/copies, k=lane%copies, n=b<2 ? 3 : 5;
            if (cfg.packet_gates) {
                const int src=b<2 ? 0 : T::Q, off=b<2 ? xv+lane : xq+k;
                for (int m=0;m<n;++m) dg += s[3+3*b+m]*t.projection[src+6*m+k];
                const Num gate=s[14+lane];
                if (gP) atomic_add_pgrad(gP+off,dg*(1.f+gate));
                dg *= P[off]*(1.f-gate*gate);
            } else {
                for (int m=0;m<n;++m) dg += s[3+3*b+m]*t.raw[3*b+m];
                dg *= 1.f-t.gate[b]*t.gate[b];
            }
        }
        if (lane < 3 && gP) atomic_add_pgrad(gP+bs+lane, s[lane]);
        if (lane == 3 && cfg.sw_mode) {
            s[14+ng] = hw[i]*w[i]*(1.f-w[i]);
            if (gP) atomic_add_pgrad(gP+bswitch, s[14+ng]);
        }
        // K >= 5 spans more than one warp of packet derivatives.
        for (int j = lane; j < T::O; j += 32) {
            const bool vec = j < T::Q;
            const int m = vec ? j/K : (j-T::Q)/T::nq;
            const int k = vec ? j%K : (j-T::Q)%T::nq;
            Num dp(0.f);
            for (int b = vec ? 0 : 2; b < (vec ? 2 : 3); ++b) {
                const int off = vec ? xv+b*K+k : xq+k;
                const Num gate = cfg.packet_gates ? s[14+b*6+k] : t.gate[b];
                const Num d = s[(vec ? 3+b*3 : 9)+m] * (1.f+gate);
                dp += d*P[off];
                if (!cfg.packet_gates && gP) atomic_add_pgrad(gP+off,d*t.projection[j]);
            }
            t.packet_grad[j] = dp;
        }
        __syncwarp();
        if (lane < ng) s[14+lane] = dg;
        __syncwarp();
        auto add = [&](Num& bar, int off, Num seed, Num v) {
            bar += seed * P[off];
            if (gP) atomic_add_pgrad(gP+off, seed * v);
        };
        for (int h = lane; h < scalar_in; h += 32) {
            Num bar(0.f), v = h < 64 ? t.h[h] : g[h-64];
            for (int a = 0; a < 3; ++a) add(bar, xs+h*3+a, s[a], v);
            if (h < 64) {
                for (int b=0;b<2*copies;++b) add(bar,gv+h*2*copies+b,s[14+b],v);
                for (int b=0;b<copies;++b) add(bar,gq+h*copies+b,s[14+2*copies+b],v);
                if (cfg.sw_mode) add(bar,sw+h,s[14+ng],v);
                add(bar, head+h, float(cfg.scale)*hE[fi], v);
                t.bar[h] = bar;
            } else t.g0[h-64] = bar;
        }
    }
}

// Serial reference for the S1-D copy-specific emitter. A scalar response
// multiplies all m of a copy, never individual Cartesian components.
template<bool Reverse, class Num, class Real>
__device__ void copy_gate_packet(const LoupFConfig& c, int sp, const Real* P,
    const Num* h, const Num V[][G1_VQ_STRIDE], const Num Q[][G1_VQ_STRIDE], Num* z, const Num* dz=nullptr,
    Num* dh=nullptr, Num dV[][G1_VQ_STRIDE]=nullptr, Num dQ[][G1_VQ_STRIDE]=nullptr, Real* gP=nullptr)
{
    for (int b=0;b<3;++b) {
        const int n=b<2 ? 3 : 5, width=b<2 ? 12 : 6;
        for (int k=0;k<6;++k) {
            const int col=b<2 ? 6*b+k : k;
            const int w=(b<2 ? c.off.W_xv : c.off.W_xq)+sp*width+col;
            const int g=(b<2 ? c.off.W_gv : c.off.W_gq)+sp*64*width+col;
            Num u(Real(0));
            for (int a=0;a<64;++a) u+=h[a]*P[g+a*width];
            Num t=num_tanh(u), gain=Real(1)+t, dw(Real(0));
            for (int m=0;m<n;++m) {
                const int j=3+3*b+m;
                Num v=b<2 ? V[m][k] : Q[m][k];
                if constexpr (Reverse) {
                    dw+=dz[j]*v;
                    (b<2 ? dV[m][k] : dQ[m][k])+=dz[j]*gain*P[w];
                } else z[j]+=v*P[w]*gain;
            }
            if constexpr (Reverse) {
                if (gP) atomic_add_pgrad(gP+w,dw*gain);
                Num du=dw*P[w]*(Real(1)-t*t);
                for (int a=0;a<64;++a) {
                    dh[a]+=du*P[g+a*width];
                    if (gP) atomic_add_pgrad(gP+g+a*width,du*h[a]);
                }
            }
        }
    }
}

template <typename Num>
__global__ void k_g1_s1_atom_fwd(
    LoupFConfig cfg, int N,
    const int* __restrict__ atom_sp, const int* __restrict__ atom_fr, const int* __restrict__ atom_hd,
    const typename ScalarOf<Num>::type* __restrict__ P,
    const Num* __restrict__ G1, Num* __restrict__ in1_raw_out, Num* __restrict__ h1_out,
    Num* __restrict__ X_out, Num* __restrict__ w_out, Num* __restrict__ E_fr_out,
    site_joint::Reference<Num>* joint=nullptr)
{
    using Real = typename ScalarOf<Num>::type;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const int sp = atom_sp[i], fi = atom_fr[i], hd = atom_hd[i];
    const int lmax = cfg.sp_lmax[sp];
    const Num* g1 = G1 + (size_t)i * cfg.M1 * cfg.CG;
    Num V1[3][G1_VQ_STRIDE], Q1[5][G1_VQ_STRIDE], h1[64];
    {
        Num O1[7][6], H4[9][4], in1[G1_MAX_IN1];
        site_project(cfg, sp, lmax, P, g1, V1, Q1, O1, H4);
        if (cfg.tensor_norm) generic_tensor<false>(cfg,V1,Q1,O1,H4,V1,Q1,O1,H4);
        if (cfg.refine) for (int k=0;k<4;++k)
            refine_channel<false,G1_VQ_STRIDE,G1_VQ_STRIDE>(P+cfg.refine_offset(sp)+2*k,&V1[0][k],&Q1[0][k]);
        if (joint && X_out) {
            for(int k=0;k<site_joint::D;++k)in1[k]=joint[i].in[k];
        } else {
            site_invariants(cfg, lmax, g1, V1, Q1, O1, H4, in1);
            if (in1_raw_out) {
                for (int k = 0; k < cfg.D_in1; ++k) in1_raw_out[(size_t)i * cfg.D_in1 + k] = in1[k];
                if (!E_fr_out && !joint) return; // standardization needs only the raw invariants
            }
            for (int k = 0; k < cfg.D_in1; ++k)
                in1[k] = site_input(cfg,k,in1[k]);
            if (joint) {
                for(int k=0;k<site_joint::D;++k)joint[i].in[k]=in1[k];
                return;
            }
        }
        site_hidden<Num>(cfg, sp, P, in1, h1, nullptr);
        if (h1_out) for (int h = 0; h < cfg.H1; ++h) h1_out[(size_t)i * cfg.H1 + h] = h1[h];
    }

    // Only the primal needs energy. The dual consumes the expert in reverse.
    if constexpr (std::is_same<Num, Real>::value) {
        Num e1(Real(0));
        const Real* uh = P + cfg.off.u_head + ((size_t)hd * cfg.S + sp) * cfg.H1;
        for (int h = 0; h < cfg.H1; ++h) e1 += uh[h] * h1[h];

        const Real* Wexp = P + cfg.off.W_exp + (size_t)sp * cfg.H1 * cfg.H_exp;
        const Real* bexp = P + cfg.off.b_exp + sp * cfg.H_exp;
        const Real* uexp = P + cfg.off.u_exp + sp * cfg.H_exp;
        for (int j = 0; j < cfg.H_exp; ++j) {
            Num acc(bexp[j]), y, dy;
            for (int h = 0; h < cfg.H1; ++h) acc += h1[h] * Wexp[h * cfg.H_exp + j];
            num_silu_and_der(acc, y, dy);
            e1 += uexp[j] * y;
        }
        atomic_add_num(&E_fr_out[fi], Real(cfg.scale) * e1);
    }

    // 5. Stage-2 Equivariant Packet Emitter x_i = z_i / sqrt(1 + ||z_i||^2) + FP32 switch w_i
    if (cfg.p_dim > 0) {
        Num z[16];
        for (int c = 0; c < 16; ++c) z[c] = Num(Real(0));

        // Scalars [0..n0-1] from [h1, G1_0]
        const int s_in = cfg.H1 + cfg.R0 * cfg.CG;
        const Real* Wxs = P + cfg.off.W_xs + (size_t)sp * s_in * cfg.n0;
        const Real* bxs = P + cfg.off.b_xs + sp * cfg.n0;
        for (int a = 0; a < cfg.n0; ++a) {
            Num acc(bxs[a]);
            for (int h = 0; h < cfg.H1; ++h) acc += h1[h] * Wxs[h * cfg.n0 + a];
            for (int r = 0; r < cfg.R0 * cfg.CG; ++r)
                acc += g1[r] * Wxs[(cfg.H1 + r) * cfg.n0 + a];
            z[a] = acc;
        }
        if (cfg.packet_gates) {
            copy_gate_packet<false>(cfg,sp,P,h1,V1,Q1,z);
        } else {
            // 2 polar vectors modulated by scalar gate (1 + tanh(gv))
            const Real* Wxv = P + cfg.off.W_xv + (size_t)sp * 2 * cfg.K1;
            const Real* Wgv = P + cfg.off.W_gv + (size_t)sp * cfg.H1 * 2;
            for (int b = 0; b < 2; ++b) {
                Num gv(Real(0));
                for (int h = 0; h < cfg.H1; ++h) gv += h1[h] * Wgv[h * 2 + b];
                Num gate = Num(Real(1)) + num_tanh(gv);
                for (int d = 0; d < 3; ++d) {
                    Num vd(Real(0));
                    for (int k = 0; k < cfg.K1; ++k) vd += V1[d][k] * Wxv[b * cfg.K1 + k];
                    z[cfg.n0 + 3*b + d] = gate * vd;
                }
            }
            // 1 orthonormal traceless quadrupole (linear path from Q1, modulated by scalar gate)
            if (cfg.has_q) {
                const Real* Wxq = P + cfg.off.W_xq + sp * cfg.K2;
                const Real* Wgq = P + cfg.off.W_gq + sp * cfg.H1;
                Num gq(Real(0));
                for (int h = 0; h < cfg.H1; ++h) gq += h1[h] * Wgq[h];
                Num gate = Num(Real(1)) + num_tanh(gq);
                for (int m = 0; m < 5; ++m) {
                    Num qm(Real(0));
                    for (int k = 0; k < cfg.K2; ++k) qm += Q1[m][k] * Wxq[k];
                    z[cfg.n0 + 6 + m] = gate * qm;
                }
            }
        }
        Num n2(Real(0));
        for (int c = 0; c < cfg.p_dim; ++c) n2 += z[c] * z[c];
        Num invd = num_rsqrt(Num(Real(1)) + n2);
        Num* xdst = X_out + (size_t)i * 16;
        for (int c = 0; c < cfg.p_dim; ++c) xdst[c] = z[c] * invd;
        for (int c = cfg.p_dim; c < 16; ++c) xdst[c] = Num(Real(0));

        if (cfg.sw_mode > 0) {
            const Real* Wsw = P + cfg.off.W_sw + sp * cfg.H1;
            Num acc(P[cfg.off.b_sw + sp]);
            for (int h = 0; h < cfg.H1; ++h) acc += h1[h] * Wsw[h];
            w_out[i] = num_sigmoid(acc);
        } else {
            w_out[i] = Num(Real(1));
        }
    }
}

// ---- Kernel 3: Stage-2 Reciprocal B2-P{8,14,16} Forward + Backward (1 thread per e2) ----
template <typename Num, int FastContext = -1, bool Compiled=false>
__global__ void k_g1_s2_b2p_fwd_bwd(
    LoupFConfig cfg, int E2, bool do_bwd,
    const int* __restrict__ e2_i, const int* __restrict__ e2_j, const int* __restrict__ e2_fr,
    const typename ScalarOf<Num>::type* __restrict__ e2_d,
    const int* __restrict__ atom_sp,
    const typename ScalarOf<Num>::type* __restrict__ P,
    const typename ScalarOf<Num>::type* __restrict__ u_at,
    const typename ScalarOf<Num>::type* __restrict__ U_fr,
    const Num* __restrict__ X,
    const Num* __restrict__ w_sw,
    const Num* __restrict__ hat_E_fr, // [B] adjoint seed (only if do_bwd)
    Num* __restrict__ E_fr_out,       // [B] (optional in the fused primal force pass)
    Num* __restrict__ hat_X_out,      // [N * 16] (only if do_bwd)
    Num* __restrict__ hat_w_out,      // [N]      (only if do_bwd)
    typename ScalarOf<Num>::type* __restrict__ F_out,  // [3 * N] primal force (if do_bwd && Num==Real)
    typename ScalarOf<Num>::type* __restrict__ W6_out, // [6 * B] primal virial (if do_bwd && Num==Real)
    typename ScalarOf<Num>::type* __restrict__ gP,     // param grads (if do_bwd && Num==Dual)
    const typename ScalarOf<Num>::type* __restrict__ table=nullptr,
    typename ScalarOf<Num>::type* __restrict__ gtable=nullptr)
{
    using Real = typename ScalarOf<Num>::type;
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= E2) return;
    constexpr bool TrainP14 = FastContext >= 0;
    const int context = TrainP14 ? FastContext : cfg.pair_kernel();
    const int i = e2_i[e], j = e2_j[e], fi = e2_fr[e];
    const int spi = atom_sp[i], spj = atom_sp[j];

    Num dx, dy, dz;
    load_edge_d<Num>(e, i, j, fi, e2_d, u_at, U_fr, dx, dy, dz);
    Num r2 = dx*dx + dy*dy + dz*dz;
    if (num_val(r2) <= Real(1e-12) || num_val(r2) >= Real(cfg.rc2 * cfg.rc2)) return;

#ifdef LOUPF_F64
    if constexpr (TrainP14 && !std::is_same_v<Num, Real>) {
        if (e == 0) atomicOr(&d_gradcheck_edge_paths, Compiled ? 0x840u : 64u);
    }
#endif
    const int p_dim = TrainP14 ? 14 : cfg.p_dim;
    const int regime = TrainP14 ? 1 : cfg.s1_regime;
    RadialBasis<Num, 4> basis;
    Num f[4], df[4];
    eval_s2_rad_edge<Num,Compiled>(cfg, P, regime, spi, spj, r2, basis, f, df, table);
    const Real inv_R2 = Real(1.0 / cfg.rc2);
    Num tx = dx * inv_R2, ty = dy * inv_R2, tz = dz * inv_R2;
    Num a[8] = {f[0], f[1], f[2]*tx, f[2]*ty, f[2]*tz, f[3]*tx, f[3]*ty, f[3]*tz};

    Num xi[16], xj[16];
    for (int c = 0; c < 16; ++c) {
        xi[c] = X[(size_t)i * 16 + c];
        xj[c] = X[(size_t)j * 16 + c];
    }

    Num wi = w_sw[i], wj = w_sw[j];
    Num e_ij = (cfg.sw_mode == SW_NONE) ? Num(Real(1))
             : ((cfg.sw_mode == SW_PROD) ? (wi * wj) : (Real(0.5) * (wi + wj)));

    Num Z[8], dxi[16], dxj[16], hat_z[8];
    for (int c = 0; c < 16; ++c) { dxi[c] = Num(Real(0)); dxj[c] = Num(Real(0)); }
    const bool reverse = TrainP14 || do_bwd;
    Num hE = reverse ? hat_E_fr[fi] : Num(Real(0));
    Num half_hE_e = Real(0.5) * hE * e_ij;
    for (int m = 0; m < 8; ++m) hat_z[m] = half_hE_e * a[m];
    Num gates[2];
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        gates[k] = (context & loup_f::B2P_CHEM) ? loup_f::chemical_gate(xi[k],xj[k]) : Num(1);
        hat_z[k] *= gates[k];
    }
    b2p_bilinear_fwd_bwd<Num>(p_dim, P + cfg.off.theta_tm, xi, xj, Z, reverse, hat_z, dxi, dxj,
                              gP ? (gP + cfg.off.theta_tm) : nullptr);

    // Use the same corrected Z for energy, switch, radial adjoints and
    // virial. Only the explicit bond-direction derivative is separate.
    const Num t[3] = {tx,ty,tz};
    Num direct[3] = {};
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        if (context & loup_f::B2P_AXIAL) {
            const int v = 3 + 3*k, off = cfg.off.theta_tm + loup_f::B2P_BASE_PARAMS + k;
            const loup_f::AxialTerm<Num> bond(xi+v,xj+v,t);
            const Real coeff = P[off];
            Z[k] += coeff*bond.value();
            if (reverse) {
                if constexpr (!std::is_same_v<Num,Real>) {
                    Real grad[] = {(hat_z[k]*bond.value()).d};
                    add_shared_gradient(__activemask()==0xffffffffu, gP+off, grad);
                }
                #pragma unroll
                for (int d=0; d<3; ++d) {
                    const Num bar = coeff*hat_z[k];
                    dxi[v+d] += bar*(bond.pj*t[d] - bond.trace*xj[v+d]);
                    dxj[v+d] += bar*(bond.pi*t[d] - bond.trace*xi[v+d]);
                    if constexpr (std::is_same_v<Num,Real>)
                        direct[d] += f[k]*gates[k]*coeff*bond.dt(xi[v+d],xj[v+d],t[d]);
                }
            }
        }
        if (context & loup_f::B2P_CHEM) {
            if (reverse) {
                const Num bar = Real(0.5)*half_hE_e*f[k]*Z[k];
                dxi[k] += bar;
                dxj[k] += bar;
            }
            Z[k] *= gates[k];
        }
    }
    if (context == loup_f::B2P_JOINT) {
        Real row[loup_f::B2P_JOINT_PARAMS];
        loup_f::bond_joint<true>(xi,xj,t,P+cfg.joint_offset(),Z,f[0],f[1],
                                  half_hE_e,dxi,dxj,direct,row);
        if constexpr (!std::is_same_v<Num,Real>)
            add_shared_gradient(__activemask()==0xffffffffu,gP+cfg.joint_offset(),row);
    } else if (context == loup_f::B2P_SCALAR) {
        #pragma unroll
        for (int k=0;k<2;++k) {
            // Six columns per bank; pad only the shuffle, never the payload.
            Real row[8]={};
            const int off=cfg.joint_offset()+6*k;
            loup_f::scalar_joint<true>(k,xi,xj,P+off,Z[k],hat_z[k],dxi,dxj,row);
            if constexpr (!std::is_same_v<Num,Real>)
                add_shared_gradient(__activemask()==0xffffffffu,gP+off,row,6);
        }
    }
    Num pair_u(Real(0));
    for (int m = 0; m < 8; ++m) pair_u += Z[m] * a[m];
    if constexpr (std::is_same_v<Num, Real>) {
        if (E_fr_out) atomic_add_num(&E_fr_out[fi], Real(0.5) * e_ij * pair_u);
    }
    if (!reverse) return;

    for (int c = 0; c < p_dim; ++c) {
        atomic_add_num(&hat_X_out[(size_t)i * 16 + c], dxi[c]);
        atomic_add_num(&hat_X_out[(size_t)j * 16 + c], dxj[c]);
    }

    if (cfg.sw_mode == SW_ARITH) {
        Num hw = Real(0.25) * hE * pair_u;
        atomic_add_num(&hat_w_out[i], hw);
        atomic_add_num(&hat_w_out[j], hw);
    } else if (cfg.sw_mode == SW_PROD) {
        Num h2 = Real(0.5) * hE * pair_u;
        atomic_add_num(&hat_w_out[i], h2 * wj);
        atomic_add_num(&hat_w_out[j], h2 * wi);
    }

    // Radial parameter gradients
    Num h0_t = Z[2]*tx + Z[3]*ty + Z[4]*tz;
    Num h1_t = Z[5]*tx + Z[6]*ty + Z[7]*tz;
    if constexpr (!std::is_same_v<Num, Real>) {
        Num hat_f[4] = {half_hE_e * Z[0], half_hE_e * Z[1], half_hE_e * h0_t, half_hE_e * h1_t};
        bwd_s2_rad_params<Num,Compiled>(cfg, P, gP, regime, spi, spj, basis, hat_f, gtable);
    }

    // Primal force & virial (only in primal pass Num == Real!)
    if constexpr (std::is_same<Num, Real>::value) {
        if (F_out) {
            Real c_r2 = Real(2) * (Z[0]*df[0] + Z[1]*df[1] + h0_t*df[2] + h1_t*df[3]);
            Real gx = half_hE_e * (c_r2 * dx + inv_R2 * (f[2]*Z[2] + f[3]*Z[5] + direct[0]));
            Real gy = half_hE_e * (c_r2 * dy + inv_R2 * (f[2]*Z[3] + f[3]*Z[6] + direct[1]));
            Real gz = half_hE_e * (c_r2 * dz + inv_R2 * (f[2]*Z[4] + f[3]*Z[7] + direct[2]));
            // Each directed edge contributes 0.5*e_ij*pair -> F_i += g, F_j -= g!
            atomic_add_real(&F_out[3*i+0],  gx); atomic_add_real(&F_out[3*i+1],  gy); atomic_add_real(&F_out[3*i+2],  gz);
            atomic_add_real(&F_out[3*j+0], -gx); atomic_add_real(&F_out[3*j+1], -gy); atomic_add_real(&F_out[3*j+2], -gz);
            if (W6_out) {
                atomic_add_real(&W6_out[6*fi+0], gx * dx); atomic_add_real(&W6_out[6*fi+1], gy * dy);
                atomic_add_real(&W6_out[6*fi+2], gz * dz); atomic_add_real(&W6_out[6*fi+3], gx * dy);
                atomic_add_real(&W6_out[6*fi+4], gx * dz); atomic_add_real(&W6_out[6*fi+5], gy * dz);
            }
        }
    }
}

// ---- Kernel 4: Optional Collective Scalar Response E_coll = 0.5 * sum w_i chi[sp_i] phi_i^2 ----
template <typename Num>
__device__ __forceinline__ void eval_coll_rad(
    const LoupFConfig& cfg, const typename ScalarOf<Num>::type* P,
    int spi, int spj, Num r2, Num& fc, Num& dfc)
{
    using Real = typename ScalarOf<Num>::type;
    Num phi[G1_NB], dphi[G1_NB];
    eval_cheb_basis(r2, Real(1.0 / cfg.rc2), Real(1.0 / (cfg.rc2 * cfg.rc2)),
                    cfg.basis_r2, Real(cfg.warp2), phi, dphi, cfg.cutoff_order);
    const int pid = g1_sym_pair(spi, spj, cfg.S);
    if (cfg.s1_regime == 0) {
        const Real* W = P + cfg.off.W_coll + pid * G1_NB;
        Num sv(Real(0)), sdv(Real(0));
        for (int k = 0; k < G1_NB; ++k) { sv += W[k] * phi[k]; sdv += W[k] * dphi[k]; }
        fc = sv; dfc = sdv;
    } else {
        const Real* W = P + cfg.off.W_coll;
        Real g = Real(1);
        if (cfg.s1_regime == 1) g = P[cfg.off.G_coll + pid];
        else {
            const Real* pi = P + cfg.off.G_coll + spi * G1_RANK_FACT;
            const Real* pj = P + cfg.off.G_coll + spj * G1_RANK_FACT;
            g = pi[0]*pj[0] + pi[1]*pj[1];
        }
        Num sv(Real(0)), sdv(Real(0));
        for (int k = 0; k < G1_NB; ++k) { sv += W[k] * phi[k]; sdv += W[k] * dphi[k]; }
        fc = g * sv; dfc = g * sdv;
    }
}

template <typename Num>
__global__ void k_g1_coll_phi_fwd(
    LoupFConfig cfg, int E2,
    const int* __restrict__ e2_i, const int* __restrict__ e2_j, const int* __restrict__ e2_fr,
    const typename ScalarOf<Num>::type* __restrict__ e2_d,
    const int* __restrict__ atom_sp,
    const typename ScalarOf<Num>::type* __restrict__ P,
    const typename ScalarOf<Num>::type* __restrict__ u_at,
    const typename ScalarOf<Num>::type* __restrict__ U_fr,
    const Num* __restrict__ X,
    Num* __restrict__ phi_out)
{
    using Real = typename ScalarOf<Num>::type;
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= E2) return;
    const int i = e2_i[e], j = e2_j[e], fi = e2_fr[e];
    Num dx, dy, dz;
    load_edge_d<Num>(e, i, j, fi, e2_d, u_at, U_fr, dx, dy, dz);
    Num r2 = dx*dx + dy*dy + dz*dz;
    if (num_val(r2) <= Real(1e-12) || num_val(r2) >= Real(cfg.rc2 * cfg.rc2)) return;
    Num fc, dfc;
    eval_coll_rad<Num>(cfg, P, atom_sp[i], atom_sp[j], r2, fc, dfc);
    atomic_add_num(&phi_out[i], fc * X[(size_t)j * 16 + 0]);
}

template <typename Num>
__global__ void k_g1_coll_atom(
    LoupFConfig cfg, int N, bool do_bwd,
    const int* __restrict__ atom_sp, const int* __restrict__ atom_fr,
    const typename ScalarOf<Num>::type* __restrict__ P,
    const Num* __restrict__ w_sw, const Num* __restrict__ phi_in,
    const Num* __restrict__ hat_E_fr,
    Num* __restrict__ E_fr_out,
    Num* __restrict__ hat_phi_out,
    Num* __restrict__ hat_w_out,
    typename ScalarOf<Num>::type* __restrict__ gP)
{
    using Real = typename ScalarOf<Num>::type;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const int sp = atom_sp[i], fi = atom_fr[i];
    const Real chi = P[cfg.off.chi + sp];
    const Num wi = w_sw[i], pi = phi_in[i];
    if (!do_bwd) {
        atomic_add_num(&E_fr_out[fi], Real(0.5) * wi * chi * pi * pi);
    } else {
        const Num hE = hat_E_fr[fi];
        hat_phi_out[i] = hE * wi * chi * pi;
        if (cfg.sw_mode > 0) atomic_add_num(&hat_w_out[i], Real(0.5) * hE * chi * pi * pi);
        if (gP) atomic_add_pgrad(&gP[cfg.off.chi + sp], Real(0.5) * hE * wi * pi * pi);
    }
}

template <typename Num>
__global__ void k_g1_coll_edge_bwd(
    LoupFConfig cfg, int E2,
    const int* __restrict__ e2_i, const int* __restrict__ e2_j, const int* __restrict__ e2_fr,
    const typename ScalarOf<Num>::type* __restrict__ e2_d,
    const int* __restrict__ atom_sp,
    const typename ScalarOf<Num>::type* __restrict__ P,
    const typename ScalarOf<Num>::type* __restrict__ u_at,
    const typename ScalarOf<Num>::type* __restrict__ U_fr,
    const Num* __restrict__ X,
    const Num* __restrict__ hat_phi,
    Num* __restrict__ hat_X_out,
    typename ScalarOf<Num>::type* __restrict__ F_out,
    typename ScalarOf<Num>::type* __restrict__ W6_out,
    typename ScalarOf<Num>::type* __restrict__ gP)
{
    using Real = typename ScalarOf<Num>::type;
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= E2) return;
    const int i = e2_i[e], j = e2_j[e], fi = e2_fr[e];
    const int spi = atom_sp[i], spj = atom_sp[j];
    Num dx, dy, dz;
    load_edge_d<Num>(e, i, j, fi, e2_d, u_at, U_fr, dx, dy, dz);
    Num r2 = dx*dx + dy*dy + dz*dz;
    if (num_val(r2) <= Real(1e-12) || num_val(r2) >= Real(cfg.rc2 * cfg.rc2)) return;

    Num fc, dfc;
    eval_coll_rad<Num>(cfg, P, spi, spj, r2, fc, dfc);
    const Num hp = hat_phi[i];
    const Num xj0 = X[(size_t)j * 16 + 0];
    atomic_add_num(&hat_X_out[(size_t)j * 16 + 0], hp * fc);

    // Parameter grads for W_coll / G_coll
    if (gP) {
        Num phi[G1_NB], dphi[G1_NB];
        eval_cheb_basis(r2, Real(1.0 / cfg.rc2), Real(1.0 / (cfg.rc2 * cfg.rc2)),
                        cfg.basis_r2, Real(cfg.warp2), phi, dphi, cfg.cutoff_order);
        const int pid = g1_sym_pair(spi, spj, cfg.S);
        Num hfc = hp * xj0;
        if (cfg.s1_regime == 0) {
            Real* gW = gP + cfg.off.W_coll + pid * G1_NB;
            for (int k = 0; k < G1_NB; ++k) atomic_add_pgrad(&gW[k], hfc * phi[k]);
        } else {
            const Real* W = P + cfg.off.W_coll;
            Real* gW = gP + cfg.off.W_coll;
            Num raw(Real(0));
            for (int k = 0; k < G1_NB; ++k) raw += W[k] * phi[k];
            Real g = Real(1);
            if (cfg.s1_regime == 1) {
                g = P[cfg.off.G_coll + pid];
                atomic_add_pgrad(&gP[cfg.off.G_coll + pid], hfc * raw);
            } else {
                const Real* pi = P + cfg.off.G_coll + spi * G1_RANK_FACT;
                const Real* pj = P + cfg.off.G_coll + spj * G1_RANK_FACT;
                Real* gpi = gP + cfg.off.G_coll + spi * G1_RANK_FACT;
                Real* gpj = gP + cfg.off.G_coll + spj * G1_RANK_FACT;
                g = pi[0]*pj[0] + pi[1]*pj[1];
                Num hg = hfc * raw;
                atomic_add_pgrad(&gpi[0], hg * pj[0]); atomic_add_pgrad(&gpj[0], hg * pi[0]);
                atomic_add_pgrad(&gpi[1], hg * pj[1]); atomic_add_pgrad(&gpj[1], hg * pi[1]);
            }
            Num hr = hfc * g;
            for (int k = 0; k < G1_NB; ++k) atomic_add_pgrad(&gW[k], hr * phi[k]);
        }
    }

    if constexpr (std::is_same<Num, Real>::value) {
        if (F_out) {
            Real c = Real(2) * hp * xj0 * dfc;
            Real gx = c * dx, gy = c * dy, gz = c * dz;
            atomic_add_real(&F_out[3*i+0],  gx); atomic_add_real(&F_out[3*i+1],  gy); atomic_add_real(&F_out[3*i+2],  gz);
            atomic_add_real(&F_out[3*j+0], -gx); atomic_add_real(&F_out[3*j+1], -gy); atomic_add_real(&F_out[3*j+2], -gz);
            if (W6_out) {
                atomic_add_real(&W6_out[6*fi+0], gx * dx); atomic_add_real(&W6_out[6*fi+1], gy * dy);
                atomic_add_real(&W6_out[6*fi+2], gz * dz); atomic_add_real(&W6_out[6*fi+3], gx * dy);
                atomic_add_real(&W6_out[6*fi+4], gx * dz); atomic_add_real(&W6_out[6*fi+5], gy * dz);
            }
        }
    }
}

// ---- Kernel 5: Optional 2-Body Pair Tail Forward + Backward ----
template <typename Num>
__global__ void k_g1_tail_fwd_bwd(
    LoupFConfig cfg, int Et, bool do_bwd,
    const int* __restrict__ et_i, const int* __restrict__ et_j, const int* __restrict__ et_fr,
    const typename ScalarOf<Num>::type* __restrict__ et_d,
    const int* __restrict__ atom_sp,
    const typename ScalarOf<Num>::type* __restrict__ P,
    const typename ScalarOf<Num>::type* __restrict__ u_at,
    const typename ScalarOf<Num>::type* __restrict__ U_fr,
    const Num* __restrict__ hat_E_fr,
    Num* __restrict__ E_fr_out,
    typename ScalarOf<Num>::type* __restrict__ F_out,
    typename ScalarOf<Num>::type* __restrict__ W6_out,
    typename ScalarOf<Num>::type* __restrict__ gP)
{
    using Real = typename ScalarOf<Num>::type;
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= Et) return;
    const int i = et_i[e], j = et_j[e], fi = et_fr[e];
    Num dx, dy, dz;
    load_edge_d<Num>(e, i, j, fi, et_d, u_at, U_fr, dx, dy, dz);
    Num r2 = dx*dx + dy*dy + dz*dz;
    if (num_val(r2) <= Real(1e-12) || num_val(r2) >= Real(cfg.rc_tail * cfg.rc_tail)) return;

    Num phi[G1_NB], dphi[G1_NB];
    eval_cheb_basis(r2, Real(1.0 / cfg.rc_tail), Real(1.0 / (cfg.rc_tail * cfg.rc_tail)),
                    cfg.basis_r2, Real(0), phi, dphi, cfg.cutoff_order);
    const int pid = g1_sym_pair(atom_sp[i], atom_sp[j], cfg.S);
    const Real* W = P + cfg.off.W_tail + pid * cfg.tail_k;
    if (!do_bwd) {
        Num v(Real(0));
        for (int k = 0; k < cfg.tail_k; ++k) v += W[k] * phi[k];
        atomic_add_num(&E_fr_out[fi], Real(0.5) * v);
    } else {
        const Num hE = Real(0.5) * hat_E_fr[fi];
        if (gP) {
            Real* gW = gP + cfg.off.W_tail + pid * cfg.tail_k;
            for (int k = 0; k < cfg.tail_k; ++k) atomic_add_pgrad(&gW[k], hE * phi[k]);
        }
        if constexpr (std::is_same<Num, Real>::value) {
            if (F_out) {
                Real dv(0);
                for (int k = 0; k < cfg.tail_k; ++k) dv += W[k] * dphi[k];
                Real c = Real(2) * hE * dv;
                Real gx = c * dx, gy = c * dy, gz = c * dz;
                atomic_add_real(&F_out[3*i+0],  gx); atomic_add_real(&F_out[3*i+1],  gy); atomic_add_real(&F_out[3*i+2],  gz);
                atomic_add_real(&F_out[3*j+0], -gx); atomic_add_real(&F_out[3*j+1], -gy); atomic_add_real(&F_out[3*j+2], -gz);
                if (W6_out) {
                    atomic_add_real(&W6_out[6*fi+0], gx * dx); atomic_add_real(&W6_out[6*fi+1], gy * dy);
                    atomic_add_real(&W6_out[6*fi+2], gz * dz); atomic_add_real(&W6_out[6*fi+3], gx * dy);
                    atomic_add_real(&W6_out[6*fi+4], gx * dz); atomic_add_real(&W6_out[6*fi+5], gy * dz);
                }
            }
        }
    }
}

// ---- Kernel 6: Stage-1 Atom Backward (exact reverse of Kernel 2 -> hat_G1 + all atom param grads) ----
template <typename Num>
__global__ void k_g1_s1_atom_bwd(
    LoupFConfig cfg, int N,
    const int* __restrict__ atom_sp, const int* __restrict__ atom_fr, const int* __restrict__ atom_hd,
    const typename ScalarOf<Num>::type* __restrict__ P,
    const Num* __restrict__ G1,
    const Num* __restrict__ hat_E_fr,
    const Num* __restrict__ hat_X,
    const Num* __restrict__ hat_w,
    Num* __restrict__ hat_G1_out,
    typename ScalarOf<Num>::type* __restrict__ gP,
    site_joint::Reference<Num>* joint=nullptr,bool resume=false)
{
    using Real = typename ScalarOf<Num>::type;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const int sp = atom_sp[i], fi = atom_fr[i], hd = atom_hd[i];
    const int lmax = cfg.sp_lmax[sp];
    const Num* g1 = G1 + (size_t)i * cfg.M1 * cfg.CG;

    Num V1[3][G1_VQ_STRIDE], Q1[5][G1_VQ_STRIDE], O1[7][6], H4[9][4];
    Num in1[G1_MAX_IN1], h1[64], dh1_pre[64];
    site_project(cfg, sp, lmax, P, g1, V1, Q1, O1, H4);
    if (cfg.tensor_norm) generic_tensor<false>(cfg,V1,Q1,O1,H4,V1,Q1,O1,H4);
    if (cfg.refine) for (int k=0;k<4;++k)
        refine_channel<false,G1_VQ_STRIDE,G1_VQ_STRIDE>(P+cfg.refine_offset(sp)+2*k,&V1[0][k],&Q1[0][k]);
    if (!resume) {
        if(joint) {
            for(int k=0;k<site_joint::D;++k)in1[k]=joint[i].in[k];
        } else {
            site_invariants(cfg, lmax, g1, V1, Q1, O1, H4, in1);
            for (int k = 0; k < cfg.D_in1; ++k)
                in1[k] = site_input(cfg,k,in1[k]);
        }
        site_hidden(cfg, sp, P, in1, h1, dh1_pre);
    }

    // Adjoints to accumulate
    Num hat_h1[64];
    for (int h = 0; h < cfg.H1; ++h) hat_h1[h] = Num(Real(0));
    Num dV1[3][G1_VQ_STRIDE], dQ1[5][G1_VQ_STRIDE], dO1[7][6], dH4[9][4];
    for (int d = 0; d < 3; ++d) for (int k = 0; k < cfg.K1; ++k) dV1[d][k] = Num(Real(0));
    for (int m = 0; m < 5; ++m) for (int k = 0; k < cfg.K2; ++k) dQ1[m][k] = Num(Real(0));
    for (int m = 0; m < 7; ++m) for (int k = 0; k < cfg.K3; ++k) dO1[m][k] = Num(Real(0));
    for (int m = 0; m < 9; ++m) for (int k = 0; k < cfg.K4; ++k) dH4[m][k] = Num(Real(0));
    Num hat_g0[16];
    for (int r = 0; r < cfg.R0 * cfg.CG; ++r) hat_g0[r] = Num(Real(0));

    Num din1[G1_MAX_IN1];
    if (resume) {
        auto& t=joint[i];
        for(int k=0;k<site_joint::D;++k)din1[k]=t.dh[k];
        for(int k=0;k<10;++k)hat_g0[k]=t.dg[k];
        for(int m=0;m<3;++m)for(int k=0;k<6;++k)dV1[m][k]=t.dv[m][k];
        for(int m=0;m<5;++m)for(int k=0;k<6;++k)dQ1[m][k]=t.dq[m][k];
    } else {
    // ---- Backward 5: Stage-2 packet emitter & switch ----
    if (cfg.p_dim > 0) {
        // Recompute z, x, invd, gates
        Num z[16], raw_v[2][3], raw_q[5], gv_t[2], gq_t(Real(0));
        for (int c = 0; c < 16; ++c) z[c] = Num(Real(0));
        const int s_in = cfg.H1 + cfg.R0 * cfg.CG;
        const Real* Wxs = P + cfg.off.W_xs + (size_t)sp * s_in * cfg.n0;
        const Real* bxs = P + cfg.off.b_xs + sp * cfg.n0;
        for (int a = 0; a < cfg.n0; ++a) {
            Num acc(bxs[a]);
            for (int h = 0; h < cfg.H1; ++h) acc += h1[h] * Wxs[h * cfg.n0 + a];
            for (int r = 0; r < cfg.R0 * cfg.CG; ++r) acc += g1[r] * Wxs[(cfg.H1 + r) * cfg.n0 + a];
            z[a] = acc;
        }
        if (cfg.packet_gates) {
            copy_gate_packet<false>(cfg,sp,P,h1,V1,Q1,z);
        } else {
            const Real* Wxv = P + cfg.off.W_xv + (size_t)sp * 2 * cfg.K1;
            const Real* Wgv = P + cfg.off.W_gv + (size_t)sp * cfg.H1 * 2;
            for (int b = 0; b < 2; ++b) {
                Num gv(Real(0));
                for (int h = 0; h < cfg.H1; ++h) gv += h1[h] * Wgv[h * 2 + b];
                gv_t[b] = num_tanh(gv);
                Num gate = Num(Real(1)) + gv_t[b];
                for (int d = 0; d < 3; ++d) {
                    Num vd(Real(0));
                    for (int k = 0; k < cfg.K1; ++k) vd += V1[d][k] * Wxv[b * cfg.K1 + k];
                    raw_v[b][d] = vd;
                    z[cfg.n0 + 3*b + d] = gate * vd;
                }
            }
            if (cfg.has_q) {
                const Real* Wxq = P + cfg.off.W_xq + sp * cfg.K2;
                const Real* Wgq = P + cfg.off.W_gq + sp * cfg.H1;
                Num gq(Real(0));
                for (int h = 0; h < cfg.H1; ++h) gq += h1[h] * Wgq[h];
                gq_t = num_tanh(gq);
                Num gate = Num(Real(1)) + gq_t;
                for (int m = 0; m < 5; ++m) {
                    Num qm(Real(0));
                    for (int k = 0; k < cfg.K2; ++k) qm += Q1[m][k] * Wxq[k];
                    raw_q[m] = qm;
                    z[cfg.n0 + 6 + m] = gate * qm;
                }
            }
        }
        Num n2(Real(0));
        for (int c = 0; c < cfg.p_dim; ++c) n2 += z[c] * z[c];
        Num invd = num_rsqrt(Num(Real(1)) + n2);
        Num xb(Real(0));
        for (int c = 0; c < cfg.p_dim; ++c) xb += (z[c] * invd) * hat_X[(size_t)i * 16 + c];
        Num dz[16];
        for (int c = 0; c < cfg.p_dim; ++c)
            dz[c] = (hat_X[(size_t)i * 16 + c] - (z[c] * invd) * xb) * invd;

        // Backprop scalars
        Real* gWxs = gP ? (gP + cfg.off.W_xs + (size_t)sp * s_in * cfg.n0) : nullptr;
        Real* gbxs = gP ? (gP + cfg.off.b_xs + sp * cfg.n0) : nullptr;
        for (int a = 0; a < cfg.n0; ++a) {
            if (gbxs) atomic_add_pgrad(&gbxs[a], dz[a]);
            for (int h = 0; h < cfg.H1; ++h) {
                hat_h1[h] += dz[a] * Wxs[h * cfg.n0 + a];
                if (gWxs) atomic_add_pgrad(&gWxs[h * cfg.n0 + a], dz[a] * h1[h]);
            }
            for (int r = 0; r < cfg.R0 * cfg.CG; ++r) {
                hat_g0[r] += dz[a] * Wxs[(cfg.H1 + r) * cfg.n0 + a];
                if (gWxs) atomic_add_pgrad(&gWxs[(cfg.H1 + r) * cfg.n0 + a], dz[a] * g1[r]);
            }
        }
        if (cfg.packet_gates) {
            copy_gate_packet<true>(cfg,sp,P,h1,V1,Q1,z,dz,hat_h1,dV1,dQ1,gP);
        } else {
            const Real* Wxv = P + cfg.off.W_xv + (size_t)sp * 2 * cfg.K1;
            const Real* Wgv = P + cfg.off.W_gv + (size_t)sp * cfg.H1 * 2;
            // Backprop 2 vectors
            Real* gWxv = gP ? (gP + cfg.off.W_xv + (size_t)sp * 2 * cfg.K1) : nullptr;
            Real* gWgv = gP ? (gP + cfg.off.W_gv + (size_t)sp * cfg.H1 * 2) : nullptr;
            for (int b = 0; b < 2; ++b) {
                Num gate = Num(Real(1)) + gv_t[b];
                Num dgate(Real(0));
                for (int d = 0; d < 3; ++d) {
                    Num ddz = dz[cfg.n0 + 3*b + d];
                    dgate += ddz * raw_v[b][d];
                    Num dv = ddz * gate;
                    for (int k = 0; k < cfg.K1; ++k) {
                        dV1[d][k] += dv * Wxv[b * cfg.K1 + k];
                        if (gWxv) atomic_add_pgrad(&gWxv[b * cfg.K1 + k], dv * V1[d][k]);
                    }
                }
                Num dgv = dgate * (Num(Real(1)) - gv_t[b] * gv_t[b]);
                for (int h = 0; h < cfg.H1; ++h) {
                    hat_h1[h] += dgv * Wgv[h * 2 + b];
                    if (gWgv) atomic_add_pgrad(&gWgv[h * 2 + b], dgv * h1[h]);
                }
            }
            // Backprop quadrupole
            if (cfg.has_q) {
                const Real* Wxq = P + cfg.off.W_xq + sp * cfg.K2;
                const Real* Wgq = P + cfg.off.W_gq + sp * cfg.H1;
                Real* gWxq = gP ? (gP + cfg.off.W_xq + sp * cfg.K2) : nullptr;
                Real* gWgq = gP ? (gP + cfg.off.W_gq + sp * cfg.H1) : nullptr;
                Num gate = Num(Real(1)) + gq_t;
                Num dgate(Real(0));
                for (int m = 0; m < 5; ++m) {
                    Num ddz = dz[cfg.n0 + 6 + m];
                    dgate += ddz * raw_q[m];
                    Num dq = ddz * gate;
                    for (int k = 0; k < cfg.K2; ++k) {
                        dQ1[m][k] += dq * Wxq[k];
                        if (gWxq) atomic_add_pgrad(&gWxq[k], dq * Q1[m][k]);
                    }
                }
                Num dgq = dgate * (Num(Real(1)) - gq_t * gq_t);
                for (int h = 0; h < cfg.H1; ++h) {
                    hat_h1[h] += dgq * Wgq[h];
                    if (gWgq) atomic_add_pgrad(&gWgq[h], dgq * h1[h]);
                }
            }
        }
        // Backprop site switch
        if (cfg.sw_mode > 0) {
            const Real* Wsw = P + cfg.off.W_sw + sp * cfg.H1;
            Real* gWsw = gP ? (gP + cfg.off.W_sw + sp * cfg.H1) : nullptr;
            Real* gbsw = gP ? (gP + cfg.off.b_sw + sp) : nullptr;
            Num acc(P[cfg.off.b_sw + sp]);
            for (int h = 0; h < cfg.H1; ++h) acc += h1[h] * Wsw[h];
            Num sw = num_sigmoid(acc);
            Num dsw_pre = hat_w[i] * sw * (Num(Real(1)) - sw);
            if (gbsw) atomic_add_pgrad(gbsw, dsw_pre);
            for (int h = 0; h < cfg.H1; ++h) {
                hat_h1[h] += dsw_pre * Wsw[h];
                if (gWsw) atomic_add_pgrad(&gWsw[h], dsw_pre * h1[h]);
            }
        }
    }

    // ---- Backward 4: Multi-head readout + expert residual ----
    {
        Num hE_s = Real(cfg.scale) * hat_E_fr[fi];
        const Real* uh = P + cfg.off.u_head + ((size_t)hd * cfg.S + sp) * cfg.H1;
        Real* guh = gP ? (gP + cfg.off.u_head + ((size_t)hd * cfg.S + sp) * cfg.H1) : nullptr;
        for (int h = 0; h < cfg.H1; ++h) {
            hat_h1[h] += hE_s * uh[h];
            if (guh) atomic_add_pgrad(&guh[h], hE_s * h1[h]);
        }
        const Real* Wexp = P + cfg.off.W_exp + (size_t)sp * cfg.H1 * cfg.H_exp;
        const Real* bexp = P + cfg.off.b_exp + sp * cfg.H_exp;
        const Real* uexp = P + cfg.off.u_exp + sp * cfg.H_exp;
        Real* gWexp = gP ? (gP + cfg.off.W_exp + (size_t)sp * cfg.H1 * cfg.H_exp) : nullptr;
        Real* gbexp = gP ? (gP + cfg.off.b_exp + sp * cfg.H_exp) : nullptr;
        Real* guexp = gP ? (gP + cfg.off.u_exp + sp * cfg.H_exp) : nullptr;
        for (int j = 0; j < cfg.H_exp; ++j) {
            Num acc(bexp[j]);
            for (int h = 0; h < cfg.H1; ++h) acc += h1[h] * Wexp[h * cfg.H_exp + j];
            Num y, dy; num_silu_and_der(acc, y, dy);
            if (guexp) atomic_add_pgrad(&guexp[j], hE_s * y);
            Num dp = hE_s * uexp[j] * dy;
            if (gbexp) atomic_add_pgrad(&gbexp[j], dp);
            for (int h = 0; h < cfg.H1; ++h) {
                hat_h1[h] += dp * Wexp[h * cfg.H_exp + j];
                if (gWexp) atomic_add_pgrad(&gWexp[h * cfg.H_exp + j], dp * h1[h]);
            }
        }

        // ---- Backward 3: Active site MLP columns -> din1 ----
        for (int k = 0; k < cfg.D_in1; ++k) din1[k] = Num(Real(0));
        Real* gW1 = gP ? (gP + cfg.off.W1) : nullptr;
        Real* gb1 = gP ? (gP + cfg.off.b1 + sp * cfg.H1) : nullptr;
        for (int h = 0; h < cfg.H1; ++h) {
            Num dp = hat_h1[h] * dh1_pre[h];
            if (gb1) atomic_add_pgrad(&gb1[h], dp);
            for (int k = 0; k < cfg.D_in1; ++k) {
                din1[k] += dp * cfg.site_weight(P,sp,k,h);
                if (gW1) {
                    Num dw=dp*in1[k];
                    atomic_add_pgrad(gW1+cfg.w1_index(sp,k,h),dw);
                    if (cfg.direct_site()) atomic_add_pgrad(gP+cfg.site_A(sp)+k*cfg.H1+h,dw);
                    else for (int j=0;j<cfg.site_rank;++j) {
                        int a=cfg.site_A(sp)+k*cfg.site_rank+j, b=cfg.site_B(sp)+h*cfg.site_rank+j;
                        atomic_add_pgrad(gP+a,dw*P[b]);
                        atomic_add_pgrad(gP+b,dw*P[a]);
                    }
                }
            }
        }
        if(joint) {
            auto& t=joint[i];
            for(int k=0;k<site_joint::D;++k)t.dh[k]=din1[k];
            for(int k=0;k<10;++k)t.dg[k]=hat_g0[k];
            for(int m=0;m<3;++m)for(int k=0;k<6;++k)t.dv[m][k]=dV1[m][k];
            for(int m=0;m<5;++m)for(int k=0;k<6;++k)t.dq[m][k]=dQ1[m][k];
            return;
        }
        for (int k = 0; k < cfg.D_in1; ++k)
            din1[k] = site_input_adj(cfg,k,in1[k],din1[k]);
    }
    }

    // ---- Backward 2: Invariants -> dV1, dQ1, dO1, dH4, hat_g0 ----
    const int v1b = (cfg.K1 > 1) ? 1 : 0, q1b = (cfg.K2 > 1) ? 1 : 0;
    const int o1b = (cfg.K3 > 1) ? 1 : 0, h1b = (cfg.K4 > 1) ? 1 : 0;
    int p = 0;
    for (int r = 0; r < cfg.R0 * cfg.CG; ++r) hat_g0[r] += din1[p++];
    for (int a = 0; a < cfg.K1; ++a)
        for (int b = a; b < cfg.K1; ++b) {
            if (!gram_pair(cfg.K1,a,b)) continue;
            Num g = din1[p++];
            for (int d = 0; d < 3; ++d) { dV1[d][a] += g * V1[d][b]; dV1[d][b] += g * V1[d][a]; }
        }
    for (int a = 0; a < cfg.K2; ++a)
        for (int b = a; b < cfg.K2; ++b) {
            if (!gram_pair(cfg.K2,a,b)) continue;
            Num g = din1[p++];
            for (int m = 0; m < 5; ++m) { dQ1[m][a] += g * Q1[m][b]; dQ1[m][b] += g * Q1[m][a]; }
        }
    for (int a = 0; a < cfg.K3; ++a)
        for (int b = a; b < cfg.K3; ++b) {
            Num g = din1[p++];
            if (lmax >= 3) for (int m = 0; m < 7; ++m) { dO1[m][a] += g * O1[m][b]; dO1[m][b] += g * O1[m][a]; }
        }
    for (int a = 0; a < cfg.K4; ++a)
        for (int b = a; b < cfg.K4; ++b) {
            Num g = din1[p++];
            if (lmax >= 4) for (int m = 0; m < 9; ++m) { dH4[m][a] += g * H4[m][b]; dH4[m][b] += g * H4[m][a]; }
        }

    auto gaunt3_bwd = [](Num gin, int cnt, const int* idx, const double* val,
                         const auto& A, int ka, auto& dA,
                         const auto& B, int kb, auto& dB,
                         const auto& C, int kc, auto& dC) {
        for (int g = 0; g < cnt; ++g) {
            int id = idx[g], m1 = id & 255, m2 = (id >> 8) & 255, m3 = id >> 16;
            Num gw = gin * Real(val[g]);
            dA[m1][ka] += gw * B[m2][kb] * C[m3][kc];
            dB[m2][kb] += gw * A[m1][ka] * C[m3][kc];
            dC[m3][kc] += gw * A[m1][ka] * B[m2][kb];
        }
    };
    gaunt3_bwd(din1[p++], d_G1_GAUNT.n112, d_G1_GAUNT.idx112, d_G1_GAUNT.val112, V1, 0,   dV1, V1, 0,   dV1, Q1, 0,   dQ1);
    gaunt3_bwd(din1[p++], d_G1_GAUNT.n112, d_G1_GAUNT.idx112, d_G1_GAUNT.val112, V1, v1b, dV1, V1, v1b, dV1, Q1, q1b, dQ1);
    gaunt3_bwd(din1[p++], d_G1_GAUNT.n112, d_G1_GAUNT.idx112, d_G1_GAUNT.val112, V1, 0,   dV1, V1, v1b, dV1, Q1, 0,   dQ1);
    gaunt3_bwd(din1[p++], d_G1_GAUNT.n222, d_G1_GAUNT.idx222, d_G1_GAUNT.val222, Q1, 0,   dQ1, Q1, 0,   dQ1, Q1, 0,   dQ1);
    gaunt3_bwd(din1[p++], d_G1_GAUNT.n222, d_G1_GAUNT.idx222, d_G1_GAUNT.val222, Q1, q1b, dQ1, Q1, q1b, dQ1, Q1, q1b, dQ1);
    if (cfg.extra_gaunt) cross_radial_triples(
        [&](int a,int b,int c) {
            gaunt3_bwd(din1[p++],d_G1_GAUNT.n112,d_G1_GAUNT.idx112,d_G1_GAUNT.val112,V1,a,dV1,V1,b,dV1,Q1,c,dQ1);
        },
        [&](int a,int b,int c) {
            gaunt3_bwd(din1[p++],d_G1_GAUNT.n222,d_G1_GAUNT.idx222,d_G1_GAUNT.val222,Q1,a,dQ1,Q1,b,dQ1,Q1,c,dQ1);
        });
    if (lmax >= 3) {
        gaunt3_bwd(din1[p++], d_G1_GAUNT.n123, d_G1_GAUNT.idx123, d_G1_GAUNT.val123, V1, 0,   dV1, Q1, 0,   dQ1, O1, 0,   dO1);
        gaunt3_bwd(din1[p++], d_G1_GAUNT.n123, d_G1_GAUNT.idx123, d_G1_GAUNT.val123, V1, v1b, dV1, Q1, q1b, dQ1, O1, o1b, dO1);
        gaunt3_bwd(din1[p++], d_G1_GAUNT.n233, d_G1_GAUNT.idx233, d_G1_GAUNT.val233, Q1, 0,   dQ1, O1, 0,   dO1, O1, 0,   dO1);
        gaunt3_bwd(din1[p++], d_G1_GAUNT.n233, d_G1_GAUNT.idx233, d_G1_GAUNT.val233, Q1, q1b, dQ1, O1, o1b, dO1, O1, o1b, dO1);
    } else p += 4;
    if (lmax >= 4) {
        gaunt3_bwd(din1[p++], d_G1_GAUNT.n134, d_G1_GAUNT.idx134, d_G1_GAUNT.val134, V1, 0,   dV1, O1, 0,   dO1, H4, 0,   dH4);
        gaunt3_bwd(din1[p++], d_G1_GAUNT.n134, d_G1_GAUNT.idx134, d_G1_GAUNT.val134, V1, v1b, dV1, O1, o1b, dO1, H4, h1b, dH4);
        gaunt3_bwd(din1[p++], d_G1_GAUNT.n224, d_G1_GAUNT.idx224, d_G1_GAUNT.val224, Q1, 0,   dQ1, Q1, 0,   dQ1, H4, 0,   dH4);
        gaunt3_bwd(din1[p++], d_G1_GAUNT.n224, d_G1_GAUNT.idx224, d_G1_GAUNT.val224, Q1, q1b, dQ1, Q1, q1b, dQ1, H4, h1b, dH4);
        gaunt3_bwd(din1[p++], d_G1_GAUNT.n334, d_G1_GAUNT.idx334, d_G1_GAUNT.val334, O1, 0,   dO1, O1, 0,   dO1, H4, 0,   dH4);
        gaunt3_bwd(din1[p++], d_G1_GAUNT.n334, d_G1_GAUNT.idx334, d_G1_GAUNT.val334, O1, o1b, dO1, O1, o1b, dO1, H4, h1b, dH4);
    }

    if (cfg.rotate_channels) {
        const int r=cfg.rotor_offset(sp);
        generic_rotate<true>(g1,P+r,V1,Q1,O1,H4,dV1,dQ1,dO1,dH4,hat_g0,gP ? gP+r : nullptr);
    }
    if (cfg.tensor_norm) generic_tensor<true>(cfg,V1,Q1,O1,H4,dV1,dQ1,dO1,dH4);
    if (cfg.refine) {
        site_project(cfg,sp,lmax,P,g1,V1,Q1,O1,H4);
        for (int k=0;k<4;++k) {
            const int off = cfg.refine_offset(sp)+2*k;
            refine_channel<true,G1_VQ_STRIDE,G1_VQ_STRIDE>(P+off,&V1[0][k],&Q1[0][k],&dV1[0][k],&dQ1[0][k],
                                     gP ? gP+off : nullptr);
        }
    }

    // ---- Backward 1: Projections -> hat_G1 & dPv1, dPq1, dPo1, dPh1 ----
    Num* hG = hat_G1_out + (size_t)i * cfg.M1 * cfg.CG;
    for (int m = 0; m < cfg.M1 * cfg.CG; ++m) hG[m] = Num(Real(0));
    for (int r = 0; r < cfg.R0 * cfg.CG; ++r) hG[r] = hat_g0[r];

    const Real* Pv = P + cfg.off.Pv1 + (size_t)sp * (cfg.R1 * cfg.CG) * cfg.K1;
    const Real* Pq = P + cfg.off.Pq1 + (size_t)sp * (cfg.R2 * cfg.CG) * cfg.K2;
    Real* gPv = gP ? (gP + cfg.off.Pv1 + (size_t)sp * (cfg.R1 * cfg.CG) * cfg.K1) : nullptr;
    for (int r = 0; r < cfg.R1; ++r)
        for (int c = 0; c < cfg.CG; ++c)
            for (int d = 0; d < 3; ++d) {
                Num s(Real(0));
                for (int k = 0; k < cfg.K1; ++k) {
                    s += dV1[d][k] * Pv[(r * cfg.CG + c) * cfg.K1 + k];
                    if (gPv) atomic_add_pgrad(&gPv[(r * cfg.CG + c) * cfg.K1 + k],
                                              dV1[d][k] * g1[(cfg.OFF1 + 3*r + d) * cfg.CG + c]);
                }
                hG[(cfg.OFF1 + 3*r + d) * cfg.CG + c] = s;
            }

    Real* gPq = gP ? (gP + cfg.off.Pq1 + (size_t)sp * (cfg.R2 * cfg.CG) * cfg.K2) : nullptr;
    for (int r = 0; r < cfg.R2; ++r)
        for (int c = 0; c < cfg.CG; ++c)
            for (int m = 0; m < 5; ++m) {
                Num s(Real(0));
                for (int k = 0; k < cfg.K2; ++k) {
                    s += dQ1[m][k] * Pq[(r * cfg.CG + c) * cfg.K2 + k];
                    if (gPq) atomic_add_pgrad(&gPq[(r * cfg.CG + c) * cfg.K2 + k],
                                              dQ1[m][k] * g1[(cfg.OFF2 + 5*r + m) * cfg.CG + c]);
                }
                hG[(cfg.OFF2 + 5*r + m) * cfg.CG + c] = s;
            }

    if (lmax >= 3) {
        const Real* Po = P + cfg.off.Po1 + (size_t)sp * (cfg.R3 * cfg.CG) * cfg.K3;
        Real* gPo = gP ? (gP + cfg.off.Po1 + (size_t)sp * (cfg.R3 * cfg.CG) * cfg.K3) : nullptr;
        for (int r = 0; r < cfg.R3; ++r)
            for (int c = 0; c < cfg.CG; ++c)
                for (int m = 0; m < 7; ++m) {
                    Num s(Real(0));
                    for (int k = 0; k < cfg.K3; ++k) {
                        s += dO1[m][k] * Po[(r * cfg.CG + c) * cfg.K3 + k];
                        if (gPo) atomic_add_pgrad(&gPo[(r * cfg.CG + c) * cfg.K3 + k],
                                                  dO1[m][k] * g1[(cfg.OFF3 + 7*r + m) * cfg.CG + c]);
                    }
                    hG[(cfg.OFF3 + 7*r + m) * cfg.CG + c] = s;
                }
    }
    if (lmax >= 4) {
        const Real* Ph = P + cfg.off.Ph1 + (size_t)sp * (cfg.R4 * cfg.CG) * cfg.K4;
        Real* gPh = gP ? (gP + cfg.off.Ph1 + (size_t)sp * (cfg.R4 * cfg.CG) * cfg.K4) : nullptr;
        for (int r = 0; r < cfg.R4; ++r)
            for (int c = 0; c < cfg.CG; ++c)
                for (int m = 0; m < 9; ++m) {
                    Num s(Real(0));
                    for (int k = 0; k < cfg.K4; ++k) {
                        s += dH4[m][k] * Ph[(r * cfg.CG + c) * cfg.K4 + k];
                        if (gPh) atomic_add_pgrad(&gPh[(r * cfg.CG + c) * cfg.K4 + k],
                                                  dH4[m][k] * g1[(cfg.OFF4 + 9*r + m) * cfg.CG + c]);
                    }
                    hG[(cfg.OFF4 + 9*r + m) * cfg.CG + c] = s;
                }
    }
}

// ---- Kernel 7: Stage-1 Edge Backward (1 thread per e1 -> exact Newton-III F, W6, and Stage-1 radial/ez grads) ----
template <typename Num, int Fast, bool Compiled>
__global__ void k_g1_s1_edge_bwd(
    LoupFConfig cfg, int E1,
    const int* __restrict__ e1_i, const int* __restrict__ e1_j, const int* __restrict__ e1_fr,
    const typename ScalarOf<Num>::type* __restrict__ e1_d,
    const int* __restrict__ atom_sp, const int* __restrict__ fr_hd,
    const typename ScalarOf<Num>::type* __restrict__ P,
    const typename ScalarOf<Num>::type* __restrict__ u_at,
    const typename ScalarOf<Num>::type* __restrict__ U_fr,
    const Num* __restrict__ hat_G1,
    typename ScalarOf<Num>::type* __restrict__ F_out,
    typename ScalarOf<Num>::type* __restrict__ W6_out,
    typename ScalarOf<Num>::type* __restrict__ gP,
    const typename ScalarOf<Num>::type* __restrict__ table,
    typename ScalarOf<Num>::type* __restrict__ gtable)
{
    using Real = typename ScalarOf<Num>::type;
    const auto& shape = edge_shape<Fast>(cfg);
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= E1) return;
    const int i = e1_i[e], j = e1_j[e], fi = e1_fr[e];
    const int spi = atom_sp[i], spj = atom_sp[j];
    const int lmax_i = cfg.sp_lmax[spi];

    Num dx, dy, dz;
    load_edge_d<Num>(e, i, j, fi, e1_d, u_at, U_fr, dx, dy, dz);
    Num r2 = dx*dx + dy*dy + dz*dz;
    const double rc=s1_edge_radius(cfg,spi,spj);
    if (num_val(r2) <= Real(1e-12) || num_val(r2) >= Real(rc * rc)) return;

    Num invr = num_rsqrt(r2);
    Num ux = dx * invr, uy = dy * invr, uz = dz * invr;

    constexpr bool primal = std::is_same_v<Num, Real>;
    Num pv[G1_MAX_RTOT], dpv[primal ? G1_MAX_RTOT : 1];
    RadialBasis<Num, G1_N_BASIS1> basis;
    const int head=cfg.ordered==2 ? fr_hd[fi] : 0;
    eval_s1_rad_edge<primal, Fast, Compiled>(cfg, P, table, spi, spj, head, r2, rc, basis, pv, dpv);

    const Num* hGi = hat_G1 + (size_t)i * shape.M1 * shape.CG;
    const Real* ez = P + cfg.off.ez + spj * shape.CG;
    Num hat_ez[G1_MAX_CG] = {};
    // Visit m in ascending order, accumulating the same ez dot products in place.
    auto dAi = [&](int m, Num a) -> Num {
        Num s(Real(0));
        for (int c = 0; c < shape.CG; ++c) {
            Num h = hGi[m * shape.CG + c];
            if constexpr (!primal) hat_ez[c] += h * a;
            s += h * ez[c];
        }
        return s;
    };

    Num hat_p[G1_MAX_RTOT];
    for (int r = 0; r < shape.RTOT; ++r) hat_p[r] = Num(Real(0));

    Num gux(Real(0)), guy(Real(0)), guz(Real(0));

    // l = 0
    for (int r = 0; r < shape.R0; ++r) hat_p[r] = dAi(r, pv[r]);
    // l = 1
    for (int r = 0; r < shape.R1; ++r) {
        int b = shape.OFF1 + 3*r;
        Num pr = pv[shape.R0 + r];
        Num a0 = dAi(b+0, pr*ux), a1 = dAi(b+1, pr*uy), a2 = dAi(b+2, pr*uz);
        hat_p[shape.R0 + r] = a0*ux + a1*uy + a2*uz;
        gux += a0*pr; guy += a1*pr; guz += a2*pr;
    }
    // l = 2
    {
        Num y2[5], gy2[5];
        eval_sh2_num(ux, uy, uz, y2);
        for (int m = 0; m < 5; ++m) gy2[m] = Num(Real(0));
        for (int r = 0; r < shape.R2; ++r) {
            int b = shape.OFF2 + 5*r;
            Num pr = pv[shape.R0 + shape.R1 + r];
            Num hp(Real(0));
            for (int m = 0; m < 5; ++m) {
                Num am = dAi(b+m, pr * y2[m]);
                hp += am * y2[m];
                gy2[m] += am * pr;
            }
            hat_p[shape.R0 + shape.R1 + r] = hp;
        }
        eval_sh2_bwd_num(ux, uy, uz, gy2, gux, guy, guz);
    }
    // l = 3
    if (lmax_i >= 3) {
        Num y3[7], gy3[7];
        eval_sh3_num(ux, uy, uz, y3);
        for (int m = 0; m < 7; ++m) gy3[m] = Num(Real(0));
        for (int r = 0; r < shape.R3; ++r) {
            int b = shape.OFF3 + 7*r;
            Num pr = pv[shape.R0 + shape.R1 + shape.R2 + r];
            Num hp(Real(0));
            for (int m = 0; m < 7; ++m) {
                Num am = dAi(b+m, pr * y3[m]);
                hp += am * y3[m];
                gy3[m] += am * pr;
            }
            hat_p[shape.R0 + shape.R1 + shape.R2 + r] = hp;
        }
        eval_sh3_bwd_num(ux, uy, uz, gy3, gux, guy, guz);
    }
    // l = 4
    if (lmax_i >= 4) {
        Num y4[9], gy4[9];
        eval_sh4_num(ux, uy, uz, y4);
        for (int m = 0; m < 9; ++m) gy4[m] = Num(Real(0));
        for (int r = 0; r < shape.R4; ++r) {
            int b = shape.OFF4 + 9*r;
            Num pr = pv[shape.R0 + shape.R1 + shape.R2 + shape.R3 + r];
            Num hp(Real(0));
            for (int m = 0; m < 9; ++m) {
                Num am = dAi(b+m, pr * y4[m]);
                hp += am * y4[m];
                gy4[m] += am * pr;
            }
            hat_p[shape.R0 + shape.R1 + shape.R2 + shape.R3 + r] = hp;
        }
        eval_sh4_bwd_num(ux, uy, uz, gy4, gux, guy, guz);
    }

    // Parameter grads: ez[spj][c] and Stage-1 radials
    if constexpr (!primal) {
        for (int c = 0; c < shape.CG; ++c)
            atomic_add_pgrad(&gP[cfg.off.ez + spj * shape.CG + c], hat_ez[c]);
        bwd_s1_rad_params<Fast, Compiled>(cfg, P, gP, table, gtable, spi, spj, head, basis, hat_p);
    }

    // Primal force & virial: exact equal-and-opposite (+g, -g) -> Newton III to machine precision!
    if constexpr (std::is_same<Num, Real>::value) {
        if (F_out) {
            Real c_r2(0);
            for (int r = 0; r < shape.RTOT; ++r) c_r2 += hat_p[r] * dpv[r];
            Real gdot = gux*ux + guy*uy + guz*uz;
            Real gx = Real(2)*c_r2*dx + invr * (gux - gdot*ux);
            Real gy = Real(2)*c_r2*dy + invr * (guy - gdot*uy);
            Real gz = Real(2)*c_r2*dz + invr * (guz - gdot*uz);
            atomic_add_real(&F_out[3*i+0],  gx); atomic_add_real(&F_out[3*i+1],  gy); atomic_add_real(&F_out[3*i+2],  gz);
            atomic_add_real(&F_out[3*j+0], -gx); atomic_add_real(&F_out[3*j+1], -gy); atomic_add_real(&F_out[3*j+2], -gz);
            if (W6_out) {
                atomic_add_real(&W6_out[6*fi+0], gx * dx); atomic_add_real(&W6_out[6*fi+1], gy * dy);
                atomic_add_real(&W6_out[6*fi+2], gz * dz); atomic_add_real(&W6_out[6*fi+3], gx * dy);
                atomic_add_real(&W6_out[6*fi+4], gx * dz); atomic_add_real(&W6_out[6*fi+5], gy * dz);
            }
        }
    }
}

// ---- Loss & Seed Kernel (computes L = wE*(E/N)^2 + wF*|F|^2 + wS*|W/V|^2 and exact Dual seeds) ----
template <typename Real>
__global__ void k_g1_loss_and_seeds(
    int B, int N, Real wE, Real wF, Real wS,
    const int* __restrict__ fr_n, const int* __restrict__ fr_hasE,
    const int* __restrict__ fr_hasF, const int* __restrict__ fr_hasS,
    const Real* __restrict__ fr_w, const Real* __restrict__ fr_vol,
    const Real* __restrict__ E_pred, const Real* __restrict__ E_ref,
    const Real* __restrict__ W6_pred, const Real* __restrict__ W6_ref,
    const int* __restrict__ atom_fr,
    const Real* __restrict__ F_pred, const Real* __restrict__ F_ref,
    double* __restrict__ loss_out,      // [1]
    Dual<Real>* __restrict__ hat_E_out, // [B] Dual(1, lambda_E)
    Real* __restrict__ u_at_out,        // [3 * N] -dL/dF_i
    Real* __restrict__ U_fr_out,        // [6 * B] dL/dW6_fr (with off-diags halved for symmetric matvec!)
    int force_sites, Real force_huber, Real pressure_huber,
    const int* __restrict__ fr_hd, int delta_head, Real center_weight,
    Objective objective, const int* labels)
{
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    // Preserve the native sum (B times the batch mean) before global clipping.
    // Label counts are unweighted; a branch with zero labels never divides.
    auto sign = [](Real x) { return Real((x > 0) - (x < 0)); };
    // Frame energies & stresses
    if (tid < B) {
        Real wf = fr_w[tid];
        Real lamE = Real(0);
        if (fr_hasE[tid] && wE > Real(0)) {
            Real invN = Real(1) / Real(fr_n[tid]);
            Real de = (E_pred[tid] - E_ref[tid]) * invN;
            if (objective.atoms) wE *= Real(B) / Real(labels[0]);
            if (objective.absolute) {
                atomicAdd(loss_out, double(wf * wE * fabs(de)));
                lamE = wf * wE * sign(de) * invN;
            } else {
                atomicAdd(loss_out, (double)(wf * wE * de * de));
                lamE = Real(2) * wf * wE * de * invN;
            }
        }
        hat_E_out[tid] = Dual<Real>(Real(1), lamE);

        if (fr_hasS[tid] && wS > Real(0) && fr_vol[tid] > Real(1e-9)) {
            Real invD = Real(1) / (objective.virial_atom ? Real(fr_n[tid]) : fr_vol[tid]);
            if (objective.atoms) wS *= Real(B) / Real(labels[2]);
            Real sc = wf * wS / Real(6);
            // Project the diagonal residual onto the hydrostatic direction.
            // Robustify only that mode; never downweight shear, E or F with it.
            Real mean=0, hydro=0;
            if (pressure_huber>0) {
                for (int k=0;k<3;++k) mean+=W6_pred[6*tid+k]-W6_ref[6*tid+k];
                mean*=invD/Real(3);
                Real r=sqrt(pressure_huber*pressure_huber+mean*mean);
                hydro=mean*(pressure_huber/r);
                atomicAdd(loss_out,double(Real(3)*sc*mean*mean*(Real(2)*pressure_huber/(r+pressure_huber))));
            }
            // Voigt-6: {xx, yy, zz, xy, xz, yz}; off-diag stress terms count once each in 6-comp MSE
            for (int k = 0; k < 6; ++k) {
                Real ds = (W6_pred[6*tid + k] - W6_ref[6*tid + k]) * invD;
                Real dL_dWk;
                if (objective.absolute) {
                    atomicAdd(loss_out, double(sc * fabs(ds)));
                    dL_dWk = sc * sign(ds) * invD;
                } else {
                    if (k<3) ds-=mean;
                    atomicAdd(loss_out, (double)(sc * ds * ds));
                    if (k<3) ds+=hydro;
                    dL_dWk = Real(2) * sc * ds * invD;
                }
                // Since W_xy = sum gx*dy and U_fr*d uses U[3]*(gx*dy + gy*dx) -> use 0.5 for symmetric off-diag!
                // Wait: W_xy is symmetric by rotational invariance, so (0.5*dL_dWxy)*(gx*dy + gy*dx) = dL_dWxy * W_xy!
                U_fr_out[6*tid + k] = (k < 3) ? dL_dWk : (Real(0.5) * dL_dWk);
            }
        } else {
            for (int k = 0; k < 6; ++k) U_fr_out[6*tid + k] = Real(0);
        }
    }
    // Atom forces
    if (tid < N) {
        int fi = atom_fr[tid];
        if (fr_hasF[fi] && wF > Real(0)) {
            Real wf = fr_w[fi];
            Real sites = Real(force_sites ? force_sites : fr_n[fi]);
            Real df[3];
            for (int d = 0; d < 3; ++d) df[d] = F_pred[3*tid + d] - F_ref[3*tid + d];
            if (objective.absolute) {
                // Vector norm, not RMS or three componentwise absolute errors.
                Real r;
                if constexpr (std::is_same_v<Real,float>) r = norm3df(df[0],df[1],df[2]);
                else r = norm3d(df[0],df[1],df[2]);
                Real scale = wf * wF * (objective.atoms ? Real(B)/Real(labels[1]) : Real(1)/sites);
                atomicAdd(loss_out, double(scale * r));
                for (int d=0; d<3; ++d)
                    u_at_out[3*tid+d] = r == Real(0) ? Real(0) : -scale * (df[d] / r);
                return;
            }
            Real inv3N = objective.atoms ? Real(B)/(Real(3)*Real(labels[1])) : Real(1)/(Real(3)*sites);
            Real scale = wf * wF * inv3N;
            Real center_grad[3] = {};
            if (delta_head >= 0 && fr_hd[fi] == delta_head) {
                // Both endpoints have equal weights and opposite projected
                // residuals. The antisymmetric projection is self-adjoint
                // and idempotent, including after the odd Huber derivative.
                int other = tid + ((fi & 1) ? -fr_n[fi] : fr_n[fi]);
                for (int d = 0; d < 3; ++d) {
                    Real partner = F_pred[3*other+d] - F_ref[3*other+d];
                    if (center_weight>0) {
                        // Orthogonal symmetric component, not a force at
                        // an unlabelled equilibrium. Same sign on both sites.
                        Real center = Real(0.5) * (df[d] + partner);
                        center_grad[d] = -Real(2)*scale*center_weight*center;
                        atomicAdd(loss_out,double(scale*center_weight*center*center));
                    }
                    df[d] = Real(0.5) * (df[d] - partner);
                }
            }
            if (force_huber > Real(0)) {
                // Vector pseudo-Huber on site RMS, not three axis-dependent penalties.
                // Rationalized loss retains the quadratic limit near zero residual.
                Real sq = df[0]*df[0] + df[1]*df[1] + df[2]*df[2];
                Real r = sqrt(force_huber*force_huber + sq/Real(3));
                atomicAdd(loss_out, double(scale * sq * (Real(2)*force_huber/(r + force_huber))));
                scale *= force_huber / r;
            } else {
                for (int d = 0; d < 3; ++d) atomicAdd(loss_out, double(scale * df[d] * df[d]));
            }
            for (int d = 0; d < 3; ++d) u_at_out[3*tid + d] = center_grad[d] - Real(2) * scale * df[d];
        } else {
            u_at_out[3*tid + 0] = u_at_out[3*tid + 1] = u_at_out[3*tid + 2] = Real(0);
        }
    }
}

// ============================================================================
// 5. High-Level LoupFModel<Real> Host Class (Primal Eval, Dual Backward,
//    SOAP Registration, Standardization, Checkpoint I/O, Gate 0A Export)
// ============================================================================
template <typename Real>
class LoupFModel {
public:
    LoupFConfig cfg;
    Vocab vocab;

    // Optimizer-run settings, deliberately not part of the inference checkpoint.
    Objective objective;
    int force_sites = 0;
    int delta_head = -1; // training only; requires PairedDraw, never serialized
    Real center_weight = 0;
    Real force_huber = 0;
    Real pressure_huber = 0;
    Real *d_P = nullptr, *d_ema = nullptr, *d_gP = nullptr;
    Real *d_table = nullptr, *d_gtable = nullptr;
    Real *d_second = nullptr, *d_gsecond = nullptr;

    // Reusable scratch buffers (auto-grown on demand)
    int cap_B = 0, cap_N = 0;
    Real *d_E = nullptr, *d_F = nullptr, *d_W6 = nullptr, *d_hatE_r = nullptr;
    Real *d_G1 = nullptr, *d_hG1 = nullptr, *d_in1 = nullptr;
    Real *d_X = nullptr, *d_hX = nullptr, *d_w = nullptr, *d_hw = nullptr;
    Real *d_phi = nullptr, *d_hphi = nullptr;
    // Primal reverse completes before the dual forward, so both can reuse this tape.
    void* d_site = nullptr;
    angular::State<Dual<Real>>* d_angular = nullptr;
    site_joint::State<Dual<Real>>* d_joint = nullptr;
    site_joint::Reference<Dual<Real>>* d_joint_ref = nullptr;
    Dual<Real>* d_joint_input = nullptr;
    Dual<Real>* d_ace = nullptr;
    Dual<Real> *d_mirap_q = nullptr, *d_mirap_tape = nullptr;
    Real *d_mirap_merged = nullptr, *d_mirap_stats = nullptr;
    loup_f::facto::Engine<Real> facto;
    loup_f::f4::Engine<Real> cavity;
    // Dual scratch buffers
    Dual<Real> *d_hatEd = nullptr;
    Dual<Real> *d_G1d = nullptr, *d_hG1d = nullptr;
    Dual<Real> *d_Xd = nullptr, *d_hXd = nullptr, *d_wd = nullptr, *d_hwd = nullptr;
    Dual<Real> *d_phid = nullptr, *d_hphid = nullptr;
    Real *d_u_at = nullptr, *d_U_fr = nullptr;
    double *d_loss = nullptr;

    ~LoupFModel() { destroy(); }

    void free_scratch() {
        auto f = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        f(d_E); f(d_F); f(d_W6); f(d_hatE_r);
        f(d_G1); f(d_hG1); f(d_in1); f(d_X); f(d_hX); f(d_w); f(d_hw); f(d_phi); f(d_hphi);
        f(d_hatEd); f(d_G1d); f(d_hG1d);
        f(d_Xd); f(d_hXd); f(d_wd); f(d_hwd); f(d_phid); f(d_hphid);
        f(d_u_at); f(d_U_fr); f(d_loss);
        f(d_site);
        f(d_joint); f(d_joint_input); f(d_joint_ref);
        f(d_angular);
        f(d_ace);
        f(d_mirap_q); f(d_mirap_tape); f(d_mirap_merged);
        cap_B = cap_N = 0;
    }

    void destroy() {
        free_scratch();
        facto.release();
        cavity.release();
        if (d_P)   { cudaFree(d_P); d_P = nullptr; }
        if (d_ema) { cudaFree(d_ema); d_ema = nullptr; }
        if (d_gP)  { cudaFree(d_gP); d_gP = nullptr; }
        if (d_table) { cudaFree(d_table); d_table = nullptr; }
        if (d_gtable) { cudaFree(d_gtable); d_gtable = nullptr; }
        if (d_second) { cudaFree(d_second); d_second = nullptr; }
        if (d_gsecond) { cudaFree(d_gsecond); d_gsecond = nullptr; }
        if (d_mirap_stats) { cudaFree(d_mirap_stats); d_mirap_stats = nullptr; }
    }

    bool use_site_warp() const {
        return std::is_same<Real, float>::value && warp_site_shape(cfg);
    }

    template<typename Num, class Launch>
    void with_site_tape(Launch launch) {
        dispatch_site_tape<Num>(cfg,d_site,launch);
    }

    void ensure_scratch(int B, int N) {
        if (B <= cap_B && N <= cap_N) return;
        // A short batch of larger frames must not shrink the frame capacity
        // (or vice versa). Grow atom storage geometrically across mixed sizes.
        const int next_B = std::max({B, cap_B, 16});
        const int next_N = N > cap_N ? std::max({N, cap_N + cap_N / 2, 256}) : cap_N;
        free_scratch();
        cap_B = next_B;
        cap_N = next_N;
        auto al = [](auto*& p, size_t cnt) {
            using E = typename std::remove_pointer<typename std::decay<decltype(p)>::type>::type;
            LFG1_CUDA_CHECK(cudaMalloc(&p, std::max<size_t>(1, cnt) * sizeof(E)));
        };
        al(d_E, cap_B); al(d_F, 3 * cap_N); al(d_W6, 6 * cap_B); al(d_hatE_r, cap_B);
        if (cfg.facto_s || cfg.f4) {
            al(d_hatEd,cap_B); al(d_u_at,3*cap_N); al(d_U_fr,6*cap_B); al(d_loss,1);
            return;
        }
        if (!cfg.mirap()) {
            al(d_G1, (size_t)cap_N * cfg.M1 * cfg.CG); al(d_hG1, (size_t)cap_N * cfg.M1 * cfg.CG);
        } else {
            // Real and Dual pass are disjoint in time. Keep only the larger
            // representation. No radial or angular per-edge training tape.
            al(d_mirap_q,size_t(cap_N)*cfg.D_in1);
            mirap::dispatch(cfg.mirap_m,[&](auto tier) {
                constexpr bool M=decltype(tier)::value;
                al(d_mirap_merged,size_t(cap_B)*mirap::fitting::merged_size<M>);
                if (d_gP) al(d_mirap_tape,size_t(cap_N)*mirap::fitting::tape_size<M>);
                if (!d_table) al(d_table,cfg.S*mirap::Tier<M>::coeffs);
                if (d_gP && !d_gtable) al(d_gtable,cfg.S*mirap::Tier<M>::coeffs);
            });
            if (!d_mirap_stats) {
                al(d_mirap_stats,2*cfg.D_in1);
                upload_mirap_stats();
            }
        }
        al(d_hatEd, cap_B);
        al(d_G1d, (size_t)cap_N * cfg.M1 * cfg.CG); al(d_hG1d, (size_t)cap_N * cfg.M1 * cfg.CG);
        if (cfg.p_dim) {
            al(d_X, (size_t)cap_N * 16); al(d_hX, (size_t)cap_N * 16);
            al(d_w, cap_N); al(d_hw, cap_N);
            al(d_Xd, (size_t)cap_N * 16); al(d_hXd, (size_t)cap_N * 16);
            al(d_wd, cap_N); al(d_hwd, cap_N);
        }
        if (cfg.coll_on) {
            al(d_phi, cap_N); al(d_hphi, cap_N);
            al(d_phid, cap_N); al(d_hphid, cap_N);
        }
        al(d_u_at, 3 * cap_N); al(d_U_fr, 6 * cap_B); al(d_loss, 1);
        if (use_site_warp()) with_site_tape<Dual<Real>>([&](auto* t) {
            LFG1_CUDA_CHECK(cudaMalloc(&d_site, (size_t)cap_N * sizeof(*t)));
        });
        if (cfg.angular_transport) al(d_angular,size_t(cap_N)*angular::K);
        if (cfg.ace_backbone) al(d_ace,size_t(cap_N)*cfg.ace_scratch());
        if (cfg.site_joint) {
            al(d_joint,cap_N);
            al(d_joint_input,size_t(cap_N)*site_joint::D);
            if (!use_site_warp()) al(d_joint_ref,cap_N);
        }
        // The primal adjoint of the sum of frame energies is always one.
        k_fill_ones<Real><<<(cap_B + 127) / 128, 128>>>(d_hatE_r, cap_B);
    }

    void allocate_model(const LoupFConfig& c, const Vocab& v) {
        destroy();
        cfg = c;
        vocab = v;
        cfg.S = v.S;
        cfg.n_heads = v.n_heads;
        for (int s = 0; s < v.S; ++s) { cfg.sp_z[s] = v.sp_z[s]; cfg.sp_lmax[s] = v.sp_lmax[s]; }
        cfg.finalize_layout();
        if (cfg.f4) cavity.init(v,cfg.f4);
        else if (cfg.facto_s) facto.init(v);
        else if (!cfg.mirap()) upload_gaunt_tables(use_site_warp() ? cfg.K1 : 0,cfg.extra_gaunt,cfg.s1_kind);
        if (cfg.shell_phase>=2) upload_shell_radii();

        LFG1_CUDA_CHECK(cudaMalloc(&d_P,   (size_t)cfg.off.total * sizeof(Real)));
        LFG1_CUDA_CHECK(cudaMalloc(&d_ema, (size_t)cfg.off.total * sizeof(Real)));
        LFG1_CUDA_CHECK(cudaMalloc(&d_gP,  (size_t)cfg.off.total * sizeof(Real)));
    }

    static std::vector<Real> initial_weights(const LoupFConfig& cfg, uint64_t seed, double pair_noise) {
        if (cfg.f4) return loup_f::f4::initial<Real>(cfg.f4_plan(),seed);
        if (cfg.facto_s) return loup_f::facto::initial<Real>(cfg.S,cfg.n_heads,seed);
        if (cfg.mirap()) return mirap::initial<Real>(cfg.S,cfg.n_heads,seed,cfg.mirap_m);
        std::vector<Real> hP(cfg.off.total, Real(0));
        Rng64 rng(seed);
        auto fill = [&](int off, int cnt, double sc) {
            for (int k = 0; k < cnt; ++k) hP[off + k] = Real(rng.normal() * sc);
        };
        // Start rare pairs near a shared radial filter, without tying their updates.
        // Keep E[g²]=1/4 and consume the same random draws even at zero noise.
        auto pair_gates = [&](int off, int channels) {
            const double center = 0.5 * std::sqrt(1.0 - pair_noise * pair_noise);
            for (int k = 0; k < cfg.n_pairs * channels; ++k) {
                const Real g = Real(0.5 * rng.normal());
                hP[off + k] = Real(center + pair_noise * g);
            }
        };
        if (cfg.s1_regime == 0) {
            fill(cfg.off.W_rad1, cfg.n_pairs * cfg.RTOT * G1_NB, 0.25);
        } else {
            fill(cfg.off.W_basis1, G1_N_BASIS1 * G1_NB, 0.30);
            if (cfg.spline_knots) {
                // Sample the same smooth Chebyshev draw at the control
                // abscissae, including constant endpoint extensions. Traverse
                // backwards so expansion never clobbers a pending source row.
                for (int b=G1_N_BASIS1-1;b>=0;--b) {
                    Real w[G1_NB];
                    std::copy_n(hP.data()+cfg.off.W_basis1+b*G1_NB,G1_NB,w);
                    for (int k=0;k<G1_SPLINE;++k) {
                        const int spans=G1_SPLINE-cfg.spline_degree;
                        Real x=Real(2)*std::clamp(k-cfg.spline_degree/2,0,spans)/Real(spans)-Real(1);
                        Real y=w[0]+x*w[1], a=1, t=x;
                        for (int q=2;q<G1_NB;++q) {
                            Real u=2*x*t-a;
                            y+=w[q]*u; a=t; t=u;
                        }
                        hP[cfg.off.W_basis1+b*G1_SPLINE+k]=y;
                    }
                }
            }
            fill(cfg.off.M_mix1, cfg.RTOT * G1_N_BASIS1, 1.0 / std::sqrt((double)G1_N_BASIS1));
            if (cfg.s1_regime == 1) pair_gates(cfg.off.G_pair1, G1_N_BASIS1);
            else                    fill(cfg.off.psi1, cfg.S * G1_RANK_FACT * G1_N_BASIS1, 0.65);
        }
        for (int s = 0; s < cfg.S; ++s)
            for (int c = 0; c < cfg.CG; ++c)
                hP[cfg.off.ez + s * cfg.CG + c] = Real((c == 0) ? (0.8 + 0.1 * (s % 5)) : rng.unif(-0.5, 0.5));
        fill(cfg.off.Pv1, cfg.S * (cfg.R1 * cfg.CG) * cfg.K1, 1.0 / std::sqrt((double)(cfg.R1 * cfg.CG)));
        fill(cfg.off.Pq1, cfg.S * (cfg.R2 * cfg.CG) * cfg.K2, 1.0 / std::sqrt((double)(cfg.R2 * cfg.CG)));
        fill(cfg.off.Po1, cfg.S * (cfg.R3 * cfg.CG) * cfg.K3, 1.0 / std::sqrt((double)(cfg.R3 * cfg.CG)));
        fill(cfg.off.Ph1, cfg.S * (cfg.R4 * cfg.CG) * cfg.K4, 1.0 / std::sqrt((double)(cfg.R4 * cfg.CG)));
        fill(cfg.off.W1, cfg.D_in1 * cfg.H1, 1.0 / std::sqrt((double)cfg.D_in1));
        if (cfg.overlap_bank) {
            const int n = cfg.D_in1*64;
            std::copy_n(hP.begin()+cfg.off.W1, n, hP.begin()+cfg.off.W1+n);
        }
        // All elements start from one common private block, without changing
        // the number of RNG draws for subsequent layers.
        if (cfg.private_width) {
            const int n = cfg.D_in1 * cfg.private_width;
            const auto first = hP.begin() + cfg.off.W1 + cfg.D_in1 * (cfg.H1-cfg.private_width);
            for (int s=1;s<cfg.S;++s) std::copy_n(first, n, first+s*n);
        }
        fill(cfg.off.b1, cfg.S * cfg.H1, 0.05);
        fill(cfg.off.W_exp, cfg.S * cfg.H1 * cfg.H_exp, 0.5 / std::sqrt((double)cfg.H1));
        fill(cfg.off.b_exp, cfg.S * cfg.H_exp, 0.02);
        fill(cfg.off.u_exp, cfg.S * cfg.H_exp, 0.1 / std::sqrt((double)cfg.H_exp));
        fill(cfg.off.u_head, cfg.n_heads * cfg.S * cfg.H1, 0.1 / std::sqrt((double)cfg.H1));

        if (cfg.p_dim > 0) {
            int s_in = cfg.H1 + cfg.R0 * cfg.CG;
            fill(cfg.off.W_xs, cfg.S * s_in * cfg.n0, 0.5 / std::sqrt((double)s_in));
            fill(cfg.off.b_xs, cfg.S * cfg.n0, 0.05);
            fill(cfg.off.W_xv, cfg.S * 2 * cfg.K1, 0.6 / std::sqrt((double)cfg.K1));
            // Same random stream as V35. Copy each original logit into
            // independent columns, so the initial PES agrees in real arithmetic.
            auto init_gates=[&](int off,int blocks) {
                const int n=cfg.S*cfg.H1*blocks;
                fill(off,n,0.2/std::sqrt(double(cfg.H1)));
                if (cfg.packet_gates)
                    for (int j=n-1;j>=0;--j) std::fill_n(hP.data()+off+6*j,6,Real(hP[off+j]));
            };
            init_gates(cfg.off.W_gv,2);
            if (cfg.has_q) {
                fill(cfg.off.W_xq, cfg.S * cfg.K2, 0.6 / std::sqrt((double)cfg.K2));
                init_gates(cfg.off.W_gq,1);
            }
            if (cfg.sw_mode > 0) {
                fill(cfg.off.W_sw, cfg.S * cfg.H1, 0.1 / std::sqrt((double)cfg.H1));
                for (int s = 0; s < cfg.S; ++s) hP[cfg.off.b_sw + s] = Real(1.0);
            }
            // Do not perturb the shared radial initialization in paired runs.
            if (cfg.pair_context & loup_f::B2P_AXIAL) {
                fill(cfg.off.theta_tm, loup_f::B2P_BASE_PARAMS, 0.12);
                hP[cfg.off.theta_tm+loup_f::B2P_BASE_PARAMS] = Real(0.12);
                hP[cfg.off.theta_tm+loup_f::B2P_BASE_PARAMS+1] = Real(-0.12);
            } else fill(cfg.off.theta_tm, cfg.message_pass==8 ? 64 : cfg.n_tm, 0.12);
            if (cfg.field_energy())
                for (int k=cfg.n_tm;k<loup_f::B2P_BASE_PARAMS;++k) rng.normal();
            if (cfg.s1_regime == 0) fill(cfg.off.W_rad2, cfg.n_pairs * 4 * G1_NB, 0.25);
            else {
                fill(cfg.off.W_basis2, cfg.filters2() * G1_NB, 0.30);
                if (cfg.s1_regime == 1) pair_gates(cfg.off.G_pair2, cfg.filters2());
                else                    fill(cfg.off.psi2, cfg.S * G1_RANK_FACT * 4, 0.65);
                // Start on the exact mode-9 surface without changing the RNG stream.
                if (cfg.split_transport()) {
                    auto* w=hP.data()+cfg.off.W_basis2;
                    std::copy_n(w,cfg.transport_shift(),w+cfg.transport_shift());
                }
            }
            if (cfg.coll_on) {
                fill(cfg.off.chi, cfg.S, 0.10);
                if (cfg.s1_regime == 0) fill(cfg.off.W_coll, cfg.n_pairs * G1_NB, 0.20);
                else {
                    fill(cfg.off.W_coll, G1_NB, 0.25);
                    fill(cfg.off.G_coll, (cfg.s1_regime == 1) ? cfg.n_pairs : (cfg.S * G1_RANK_FACT), 0.5);
                }
            }
        }
        if (cfg.tail_k > 0) fill(cfg.off.W_tail, cfg.n_pairs * cfg.tail_k, 0.05);
        if (cfg.radial_bank()) {
            // Constant, scalar/vector/tensor sender; receiver; bounded
            // self-contraction and output gain. Both modes share these draws.
            for (int c=0;c<4;++c) {
                Real* p=hP.data()+cfg.off.theta_tm+16*c;
                p[0]+=Real(0.5); p[7]+=Real(0.8);
                for (int k=1;k<=6;++k) { p[k]*=Real(3); p[7+k]*=Real(3); }
                p[15]=Real(c%2 ? -0.3 : 0.3);
            }
            if (cfg.message_size()) fill(cfg.message_offset(),cfg.message_size(),0.02);
            // Same random stream as mode 7. Small nonzero keys exercise both
            // normalization paths in the initial analytical gradient check.
            if (cfg.message_pass==8) for (int c=0;c<4;++c) {
                Real* key=hP.data()+cfg.off.theta_tm+64+8*c;
                for (int k=0;k<8;++k) key[k]=Real(((c+k)&1) ? 0.04 : -0.04);
            }
        } else if (cfg.field_energy()) {
            for (int i=0;i<cfg.S;++i) {
                Rng64 local(seed ^ (0xd1b54a32d192ed03ULL*cfg.sp_z[i]));
                Real* p=hP.data()+cfg.message_offset()+cfg.message_stride()*i;
                for (int k=0;k<cfg.message_stride();++k) p[k]=Real(0.25*local.normal());
            }
        } else if (cfg.adaptive_transport()) {
            // Keep the shared V24 and static-transport draws paired.
            for (int i=0;i<cfg.S;++i) {
                Rng64 local(seed ^ (0xd1b54a32d192ed03ULL*cfg.sp_z[i]));
                Real* p=hP.data()+cfg.message_offset()+cfg.message_stride()*i;
                for (int k=0;k<cfg.message_stride();++k) p[k]=Real(0.125*local.normal());
                for (int k=0;k<3;++k) p[k*13+k]+=Real(0.25);
            }
        } else if (cfg.message_pass==5) {
            for (int i=0;i<cfg.S;++i) {
                Real* p=hP.data()+cfg.message_offset()+8*i;
                std::fill_n(p,6,Real(0.25));
                p[6]=p[7]=Real(0);
            }
        } else if (cfg.message_pass) {
            for (int k=0;k<2*cfg.S;++k) {
                Real* p=hP.data()+cfg.message_offset()+4*k;
                p[0]=p[1]=p[3]=Real(1);
                p[2]=Real(0.5);
            }
        }

        if (cfg.rotate_channels) {
            for (int s=0;s<cfg.S;++s) {
                Rng64 local(seed ^ (0x94d049bb133111ebULL*cfg.sp_z[s]));
                for (int j=0;j<cfg.rotor_size;++j)
                    hP[cfg.rotor_offset(s)+j]=Real(0.02*local.normal());
            }
        }
        // Preserve the shared draw of the corresponding rank-zero model.
        if (cfg.site_rank) {
            // Low-rank adaptation (Hu et al., arXiv:2106.09685). Small
            // nonzero B on fresh fits tests both factors from step one.
            // Keep the initial variance of A B^T independent of rank.
            const double scale=1/std::sqrt(double(cfg.D_in1));
            // Match rank 32 at initialization; only the parameterization
            // and its SOAP geometry change, not the initial function.
            const int r=cfg.direct_site() ? 32 : cfg.site_rank;
            const double b_scale=0.01*std::sqrt(8.0/r);
            std::vector<Real> factors(cfg.direct_site() ? (cfg.D_in1+cfg.H1)*r : 0);
            for (int s=0;s<cfg.S;++s) {
                Rng64 local(seed ^ (0xd1b54a32d192ed03ULL*cfg.sp_z[s]));
                Real* a=cfg.direct_site() ? factors.data() : &hP[cfg.site_A(s)];
                Real* b=cfg.direct_site() ? a+cfg.D_in1*r : &hP[cfg.site_B(s)];
                for (int k=0;k<cfg.D_in1*r;++k) a[k]=Real(scale*local.normal());
                for (int k=0;k<cfg.H1*r;++k) b[k]=Real(b_scale*local.normal());
                if (cfg.direct_site()) {
                    for (int k=0;k<cfg.D_in1;++k)
                        for (int h=0;h<cfg.H1;++h) {
                            Real d=0;
                            for (int j=0;j<r;++j) d+=a[k*r+j]*b[h*r+j];
                            hP[cfg.site_A(s)+k*cfg.H1+h]=d;
                        }
                }
            }
        }
        if (cfg.matrix_depth) {
            for (int s=0;s<cfg.S;++s) {
                Rng64 local(seed ^ (0x94d049bb133111ebULL*cfg.sp_z[s]));
                for (int k=0;k<cfg.matrix_depth*cfg.matrix_layer;++k)
                    hP[cfg.matrix_offset(s)+k]=Real((k%18<9 ? 1./std::sqrt(3.) : 0.25/std::sqrt(cfg.matrix_rank))*local.normal());
            }
        }
        if (cfg.tensor_rank) {
            const double output_scale=0.25/std::sqrt(double(cfg.tensor_rank));
            for (int s=0;s<cfg.S;++s) {
                Rng64 local(seed ^ (0x9e3779b97f4a7c15ULL*cfg.sp_z[s]));
                for (int k=0;k<cfg.pooled_stride();++k)
                    hP[cfg.pooled_offset(s)+k]=Real((k%16<12 ? 0.5 : output_scale)*local.normal());
            }
        }
        // Same initial scalar filter in both modes. Keep the RNG sequence
        // identical to V24. An imported V24 starts with zero filters instead.
        for (int s=0;cfg.relay && s<cfg.S;++s) {
            Real* row=hP.data()+cfg.relay_offset(s);
            for (int k=0;k<cfg.relay_stride();k+=3) row[k]=Real(0.25);
        }
        if (cfg.chemical_mix) {
            fill(cfg.mix_offset(0),2*cfg.S*cfg.mix_size(),0.20);
            // Exact V14 cold start. A random, B zero gives B a live gradient.
            for (int l=1;l<cfg.mix_terms();++l) {
                for (int s=0;s<cfg.S;++s) {
                    if (cfg.role_term(l)) {
                        // Zero main effects; keep the two skew initializations
                        // paired with V19 without writing a discarded matrix.
                        for (int k=0;k<cfg.mix_size();++k) rng.normal();
                    } else fill(cfg.mix_offset(s,l),cfg.mix_size(),0.20);
                }
            }
        }
        if (cfg.ordered) {
            // Cordero radii (doi:10.1039/B801115J) and log mass initialize
            // signed sender contrasts; all entries train, including self pairs.
            for (int s=0;s<cfg.S;++s) {
                int z=cfg.sp_z[s], base=cfg.order_offset(s);
                for (int r=0;r<cfg.RTOT;++r) {
                    double prior=r&1 ? std::log(kMass[z]/50.)/3 : kCovRad[z]-1.4;
                    hP[base+r]=Real((r&2 ? -0.5 : 0.5)+0.1*prior);
                    for (int h=0;h<cfg.senders();++h)
                        hP[cfg.sender_offset(s,h)+r]=Real(0.5*prior);
                }
            }
        }
        if (cfg.angular_transport) {
            // No draws from the base stream. In each rank, [receiver v,Q;
            // sender v,Q] precedes the two v and two Q output gains.
            const double gains[8]={.15,.075,-.075,.15, -.075,.15,.15,.075};
            for(int s=0;s<cfg.S;++s) {
                Rng64 local(seed ^ (0xbf58476d1ce4e5b9ULL*cfg.sp_z[s]));
                for(int r=0;r<angular::K;++r) {
                    Real* row=hP.data()+cfg.angular_offset(s)+r*angular::width;
                    for(int k=0;k<16;++k)row[k]=Real(.5*local.normal());
                    std::copy_n(gains+4*r,4,row+16);
                }
            }
            // (constant, slope) for v→v, Q→v, Q→Q, v→Q in each rank.
            const double radial[]={1,.5,1.25,-.25,1,-.5,1.25,.25, 1,-.5,-1.25,.25,1,.5,1.25,-.25};
            std::copy_n(radial,16,hP.data()+cfg.angular_offset(cfg.S));
        }
        if (cfg.site_joint) cfg.init_site_joint(hP,false);
        if (cfg.bond_joint) {
            // Nonzero QQ and scalar-Q paths in both banks, with no change
            // to any shared draw. Only trunk lifts start at zero residual.
            const Real joint[]={Real(.36),Real(.18),Real(.75),Real(.5),
                                Real(-.36),Real(.18),Real(-.75),Real(.5)};
            std::copy_n(joint,loup_f::B2P_JOINT_PARAMS,hP.data()+cfg.joint_offset());
        } else if (cfg.scalar_joint) {
            for (int k=0;k<2;++k) {
                const Real row[]={Real(k ? -.24 : .24),Real(.16),Real(.5),Real(-.25),Real(.5),Real(.25)};
                std::copy_n(row,6,hP.data()+cfg.joint_offset()+6*k);
            }
        }
        if (cfg.refine) {
            // Identical gains across elements at start; do not perturb the
            // paired control's shared parameter draws.
            for (int s=0;s<cfg.S;++s) for (int k=0;k<4;++k) {
                hP[cfg.refine_offset(s)+2*k]   = Real(k&1 ? -0.5 : 0.5);
                hP[cfg.refine_offset(s)+2*k+1] = Real(k&2 ? -0.5 : 0.5);
            }
        }
        return hP;
    }

    static void init_ace_roles(const LoupFConfig& cfg,Real* p,uint64_t seed) {
        // Element-local streams are independent of species order and the
        // parent stream. Both sides of every rank start independently.
        for(int sp=0;sp<cfg.S;++sp) {
            Rng64 rng(seed ^ (0xd1342543de82ef95ULL*cfg.sp_z[sp]));
            Real* row=p+cfg.ace_offset(sp);
            for(int r=0;r<ace::K;++r)
                for(int k=0;k<ace::width;++k)
                    *row++=Real(rng.normal()/std::sqrt(k<24 ? 6.0 : 10.0));
            if(cfg.ace_high) {
                Rng64 high(seed ^ (0x94d049bb133111ebULL*cfg.sp_z[sp]));
                row=p+cfg.high_offset(sp);
                for(int r=0;r<ace_high::K;++r)
                    for(int n : {6,6,6,4,2,10})
                        for(int k=0;k<n;++k)*row++=Real(high.normal()/std::sqrt(double(n)));
            }
        }
    }

    void init(const LoupFConfig& c, const Vocab& v, uint64_t seed, double pair_noise = 1.0) {
        allocate_model(c,v);
        auto hP=initial_weights(cfg,seed,pair_noise);
        if(cfg.ace_backbone)init_ace_roles(cfg,hP.data(),seed);
        LFG1_CUDA_CHECK(cudaMemcpy(d_P, hP.data(), (size_t)cfg.off.total * sizeof(Real), cudaMemcpyHostToDevice));
        LFG1_CUDA_CHECK(cudaMemcpy(d_ema, hP.data(), (size_t)cfg.off.total * sizeof(Real), cudaMemcpyHostToDevice));
    }

    // Register all parameters into Blocked-SOAP + Cautious Adam optimizer (honoring cfg.freeze_s1)
    void register_optimizer(LoupFSoapOptimizer<Real>& opt) {
        auto reg_adam = [&](int off, int cnt, int is_ro = 0) {
            if (cnt > 0) opt.add_param(d_P + off, d_gP + off, d_ema + off, cnt, false, is_ro);
        };
        auto reg_soap = [&](int off, int n_blk, int rows, int cols) {
            int tot = n_blk * rows * cols;
            if (tot <= 0) return;
            int pid = opt.add_param(d_P + off, d_gP + off, d_ema + off, tot, true, 0);
            for (int b = 0; b < n_blk; ++b)
                opt.add_soap_block(pid, (long)b * rows * cols, rows, cols);
        };

        if (cfg.facto_s || cfg.f4) {
            // Keep each parent row-major and tile both axes in place. The
            // optimizer orients its small side first; preserve the parent
            // leading dimension on that side's original rows.
            auto matrix=[&](int at,int rows,int cols) {
                int pid=opt.add_param(d_P+at,d_gP+at,d_ema+at,rows*cols,true);
                for (int i=0;i<rows;i+=128) for (int j=0;j<cols;j+=128) {
                    const int m=std::min(rows-i,128),n=std::min(cols-j,128);
                    opt.add_soap_block(pid,i*cols+j,m,n);
                    auto& mt=opt.h_mats.back();
                    if (!mt.pm || !mt.pn) throw std::logic_error("Standalone matrix requires two-sided SOAP");
                    (m<=n ? mt.xi : mt.xj)=cols;
                }
            };
            if (cfg.f4) {
                const auto a=cfg.f4_plan();
                const auto l=loup_f::f4::Layout::make(a);
                reg_adam(l.emb,a.s*48);
                matrix(l.priorW,31,48); matrix(l.left,48,16); matrix(l.right,48,16);
                matrix(l.base,24,a.channels()); matrix(l.mode,16,24*a.channels());
                matrix(l.wx,128,128); matrix(l.we,48,128);
                reg_adam(l.b1,a.heads*128);
                if (a.bridge()) { matrix(l.wc,128,a.context()); reg_adam(l.bc,a.context()); }
                matrix(l.wh,128,128);
                if (a.bridge()) matrix(l.wy,128,128);
                reg_adam(l.b2,128);
                reg_adam(l.read1,128*a.heads,1); reg_adam(l.read2,128*a.heads,1);
                reg_adam(l.shift,a.heads*a.s,1); reg_adam(l.qgain,l.total-l.qgain);
                opt.finalize();
                return;
            }
            const loup_f::facto::Layout layout(cfg.S,cfg.n_heads);
            layout.visit(matrix,[&](int at,int n,bool){reg_adam(at,n);});
            reg_adam(layout.w,layout.scale-layout.w,1);
            reg_adam(layout.scale,layout.shift-layout.scale,1);
            reg_adam(layout.shift,layout.total-layout.shift,1);
            opt.finalize();
            return;
        }
        if (cfg.mirap()) {
            mirap::register_groups(cfg.S,cfg.n_heads,reg_soap,reg_adam,cfg.mirap_m);
            opt.finalize();
            return;
        }

        if (!cfg.freeze_s1) {
            if (cfg.s1_regime == 0) {
                reg_soap(cfg.off.W_rad1, cfg.n_pairs, cfg.RTOT, G1_NB);
            } else {
                reg_soap(cfg.off.W_basis1, 1, G1_N_BASIS1, cfg.radial_width());
                reg_soap(cfg.off.M_mix1,   1, cfg.RTOT, G1_N_BASIS1);
                if (cfg.s1_regime == 1) reg_adam(cfg.off.G_pair1, cfg.n_pairs * G1_N_BASIS1);
                else                    reg_adam(cfg.off.psi1,    cfg.S * G1_RANK_FACT * G1_N_BASIS1);
            }
            reg_adam(cfg.off.ez, cfg.S * cfg.CG);
            if (cfg.refine) reg_adam(cfg.refine_offset(0),8*cfg.S);
            if (cfg.relay) reg_adam(cfg.relay_offset(0),cfg.relay_stride()*cfg.S);
            if (cfg.tensor_rank) reg_soap(cfg.pooled_offset(0),cfg.S,cfg.tensor_rank,16);
            if (cfg.matrix_depth) reg_soap(cfg.matrix_offset(0),cfg.S*cfg.matrix_depth,cfg.matrix_rank,18);
            if (cfg.rotate_channels) reg_soap(cfg.rotor_offset(0),cfg.S,EdgeS1D::R0,cfg.planes);
            if (cfg.free_pairs()) reg_adam(cfg.pair_offset(0,0),cfg.pair_weights());
            if (cfg.chemical_mix) reg_soap(cfg.mix_offset(0),2*cfg.S*cfg.mix_terms(),cfg.RTOT,G1_N_BASIS1);
            if (cfg.ordered) reg_adam(cfg.order_offset(0),cfg.order_size());
            reg_soap(cfg.off.Pv1, cfg.S, cfg.R1 * cfg.CG, cfg.K1);
            reg_soap(cfg.off.Pq1, cfg.S, cfg.R2 * cfg.CG, cfg.K2);
            reg_soap(cfg.off.Po1, cfg.S, cfg.R3 * cfg.CG, cfg.K3);
            reg_soap(cfg.off.Ph1, cfg.S, cfg.R4 * cfg.CG, cfg.K4);
            const int shared = cfg.H1 - cfg.private_width;
            if (cfg.angular_transport) {
                reg_soap(cfg.angular_offset(0),cfg.S,angular::K,angular::width);
                reg_soap(cfg.angular_offset(cfg.S),1,angular::K,8);
            }
            if (cfg.site_joint) {
                reg_adam(cfg.site_joint_offset(),4);
                reg_soap(cfg.site_joint_offset()+4,3,4,site_joint::D);
            }
            if (cfg.ace_backbone) {
                reg_soap(cfg.ace_offset(),cfg.S,ace::K,ace::width);
                reg_soap(cfg.ace_offset(cfg.S),1,ace::channels,ace::outputs);
                if(cfg.ace_high) {
                    reg_soap(cfg.high_offset(),cfg.S,ace_high::K,ace_high::width);
                    reg_soap(cfg.high_offset(cfg.S),1,ace::high_channels,ace::outputs);
                }
            }
            reg_soap(cfg.off.W1, cfg.overlap_bank ? 2 : 1, cfg.D_in1, shared);
            reg_soap(cfg.off.W1 + cfg.D_in1*shared, cfg.S, cfg.D_in1, cfg.private_width);
            if (cfg.site_rank) {
                reg_soap(cfg.site_A(0),cfg.S,cfg.D_in1,cfg.site_rank);
                if (!cfg.direct_site()) reg_soap(cfg.site_B(0),cfg.S,cfg.H1,cfg.site_rank);
            }
            reg_adam(cfg.off.b1,  cfg.S * cfg.H1);
        }
        reg_soap(cfg.off.W_exp, cfg.S, cfg.H1, cfg.H_exp);
        reg_adam(cfg.off.b_exp, cfg.S * cfg.H_exp);
        reg_adam(cfg.off.u_exp, cfg.S * cfg.H_exp, 1);
        reg_adam(cfg.off.u_head, cfg.n_heads * cfg.S * cfg.H1, 1);

        if (cfg.p_dim > 0) {
            int s_in = cfg.H1 + cfg.R0 * cfg.CG;
            reg_soap(cfg.off.W_xs, cfg.S, s_in, cfg.n0);
            reg_adam(cfg.off.b_xs, cfg.S * cfg.n0);
            reg_adam(cfg.off.W_xv, cfg.S * 2 * cfg.K1);
            reg_adam(cfg.off.W_gv, cfg.S * cfg.H1 * 2 * cfg.gate_copies());
            if (cfg.has_q) {
                reg_adam(cfg.off.W_xq, cfg.S * cfg.K2);
                reg_adam(cfg.off.W_gq, cfg.S * cfg.H1 * cfg.gate_copies());
            }
            if (cfg.sw_mode > 0) {
                reg_adam(cfg.off.W_sw, cfg.S * cfg.H1);
                reg_adam(cfg.off.b_sw, cfg.S);
            }
            reg_adam(cfg.off.theta_tm, cfg.n_tm);
            if (cfg.joint_size()) reg_adam(cfg.joint_offset(),cfg.joint_size());
            if (cfg.s1_regime == 0) reg_soap(cfg.off.W_rad2, cfg.n_pairs, 4, G1_NB);
            else {
                reg_soap(cfg.off.W_basis2, 1, cfg.filters2(), G1_NB);
                if (cfg.chemical_mix==2) reg_soap(cfg.second_offset(0),cfg.S,4,G1_NB);
                if (cfg.split_transport()) {
                    reg_soap(cfg.off.W_basis2+cfg.transport_shift(),1,4,G1_NB);
                    reg_adam(cfg.off.G_pair2+cfg.transport_shift(),cfg.n_pairs*4);
                }
                if (cfg.s1_regime == 1) reg_adam(cfg.off.G_pair2, cfg.n_pairs * cfg.filters2());
                else                    reg_adam(cfg.off.psi2,    cfg.S * G1_RANK_FACT * 4);
            }
            if (cfg.coll_on) {
                reg_adam(cfg.off.chi, cfg.S);
                if (cfg.s1_regime == 0) reg_adam(cfg.off.W_coll, cfg.n_pairs * G1_NB);
                else {
                    reg_adam(cfg.off.W_coll, G1_NB);
                    reg_adam(cfg.off.G_coll, (cfg.s1_regime == 1) ? cfg.n_pairs : (cfg.S * G1_RANK_FACT));
                }
            }
        }
        if (cfg.tail_k > 0) reg_adam(cfg.off.W_tail, cfg.n_pairs * cfg.tail_k);
        if (cfg.field_energy()) reg_soap(cfg.message_offset(),cfg.S,cfg.field_dim,32);
        else if (cfg.adaptive_transport()) reg_soap(cfg.message_offset(),cfg.S,16,13);
        else if (cfg.message_size()) reg_adam(cfg.message_offset(),cfg.message_size());
        opt.finalize();
    }

    template<typename Num, bool Reverse, class T, int J>
    void launch_dense(const DevBatch<Real>& b, const Real* P, SiteTape<Num,T,J>* tape,
                      const Num* hE, Real* gP) {
        auto launch = [&](auto width) {
            constexpr int private_cols = decltype(width)::value;
            k_g1_site_dense<Num,Reverse,T,false,private_cols><<<(b.N+3)/4,128>>>(
                cfg,b.N,b.atom_sp,b.atom_fr,P,tape,hE,gP);
            if constexpr (Reverse && std::is_same_v<Num,Dual<float>>) {
                k_g1_site_dW1<private_cols><<<dim3((T::D+7)/8,(b.N+15)/16),128>>>(
                    b.N,b.atom_sp,tape,gP+cfg.off.W1);
            }
        };
        if constexpr (T::rank_eligible && J==16) {
            if (cfg.site_rank) {
                auto adapted = [&](auto rank) {
                    constexpr int R=decltype(rank)::value;
                    constexpr bool direct=R==T::H;
                    k_g1_site_dense<Num,Reverse,T,false,0,false,false,R><<<(b.N+3)/4,128,direct ? 0 : 8*R*sizeof(Num)>>>(
                        cfg,b.N,b.atom_sp,b.atom_fr,P,tape,hE,gP);
                    if constexpr (Reverse && std::is_same_v<Num,Dual<float>>)
                        k_g1_site_dW1<0,direct><<<dim3((T::D+7)/8,(b.N+15)/16),128>>>(
                            b.N,b.atom_sp,tape,gP+cfg.off.W1);
                };
                if (cfg.site_rank==8) adapted(std::integral_constant<int,8>{});
                else if (cfg.site_rank==16) adapted(std::integral_constant<int,16>{});
                else if (cfg.direct_site()) adapted(std::integral_constant<int,64>{});
                else adapted(std::integral_constant<int,32>{});
                return;
            }
        }
        if constexpr (!T::bank_eligible || J != 16) launch(std::integral_constant<int,0>{});
        else if (cfg.overlap_bank) {
            k_g1_site_dense<Num,Reverse,T,false,0,true><<<(b.N+3)/4,128>>>(
                cfg,b.N,b.atom_sp,b.atom_fr,P,tape,hE,gP);
            if constexpr (Reverse && std::is_same_v<Num,Dual<float>>)
                k_g1_bank_dW1<false><<<dim3((T::D+1)/2,(b.N+15)/16),128>>>(
                    cfg,b.N,b.atom_sp,tape,gP+cfg.off.W1);
        }
        else if (cfg.private_width) launch(std::integral_constant<int,16>{});
        else launch(std::integral_constant<int,0>{});
    }

    template<bool Back,class Num,class Tape>
    void joint_train(const DevBatch<Real>& b,const Real* P,Tape* t,Real* gP) {
        const int blocks=(b.N+3)/4;
        const Real* p=P+cfg.site_joint_offset();
        Real* grad=gP ? gP+cfg.site_joint_offset() : nullptr;
        constexpr bool mixed=!std::is_same_v<Num,Real>;
        auto* states=reinterpret_cast<site_joint::State<Num>*>(d_joint);
        Num* x=mixed ? reinterpret_cast<Num*>(d_joint_input) : nullptr;
        if constexpr (Back) site_joint::feedback<true><<<blocks,128>>>(b.N,p,t,states,grad);
        else site_joint::project<false><<<blocks,128>>>(b.N,p,t,states,x,grad,cfg);
        if(b.E1)site_joint::exchange<Back><<<(b.E1+127)/128,128>>>(b.E1,b.e1_i,b.e1_j,b.e1_fr,b.e1_d,
            Real(1/cfg.rc1),mixed ? d_u_at : nullptr,mixed ? d_U_fr : nullptr,states,d_F,d_W6);
        if constexpr (Back) site_joint::project<true><<<blocks,128>>>(b.N,p,t,states,x,grad,cfg);
        else site_joint::feedback<false><<<blocks,128>>>(b.N,p,t,states,grad);
    }

    template <typename Num>
    void site_forward(const DevBatch<Real>& b, const Real* P, const Num* G,
                      Num* raw, Num* X, Num* w, Num* E) {
        if constexpr (std::is_same<Real, float>::value) {
            if (d_site) return with_site_tape<Num>([&](auto* t) {
                using T = typename std::remove_pointer_t<decltype(t)>::T;
                constexpr size_t smem = 4*(2*T::P + T::D)*sizeof(Num);
                k_g1_site_features<Num, false><<<(b.N+3)/4, 128, smem>>>(
                    cfg, b.N, b.atom_sp, P, G, t, raw, raw && !E, nullptr, nullptr);
                if (raw && !E) return;
                if constexpr (std::is_same_v<T,SiteD>) {
                    ace::run<false,Num,std::remove_pointer_t<decltype(t)>,Real>(
                        cfg,b.N,b.atom_sp,P,G,nullptr,t,reinterpret_cast<Num*>(d_ace),nullptr);
                    if(cfg.site_joint)joint_train<false,Num>(b,P,t,nullptr);
                }
                launch_dense<Num,false>(b,P,t,nullptr,nullptr);
                k_g1_site_packet<Num, false><<<(b.N+3)/4, 128, 4*cfg.packet_scratch()*sizeof(Num)>>>(
                    cfg, b.N, b.atom_sp, b.atom_fr, b.atom_hd, P, G, t, X, w, E, nullptr, nullptr, nullptr, nullptr);
            });
        }
        auto* ref=reinterpret_cast<site_joint::Reference<Num>*>(d_joint_ref);
        if (ref && !(raw && !E)) {
            k_g1_s1_atom_fwd<Num><<<(b.N + 127) / 128, 128>>>(
                cfg,b.N,b.atom_sp,b.atom_fr,b.atom_hd,P,G,raw,nullptr,nullptr,nullptr,nullptr,ref);
            ace::run<false,Num,site_joint::Reference<Num>,Real>(
                cfg,b.N,b.atom_sp,P,G,nullptr,ref,reinterpret_cast<Num*>(d_ace),nullptr);
            joint_train<false,Num>(b,P,ref,nullptr);
        } else ref=nullptr;
        k_g1_s1_atom_fwd<Num><<<(b.N + 127) / 128, 128>>>(
            cfg, b.N, b.atom_sp, b.atom_fr, b.atom_hd, P, G, raw, nullptr, X, w, E,ref);
    }

    template <typename Num>
    void site_backward(const DevBatch<Real>& b, const Real* P, const Num* G, const Num* hE,
                       const Num* hX, const Num* hw, Num* hG, Real* gP) {
        if constexpr (std::is_same<Real, float>::value) {
            if (d_site) return with_site_tape<Num>([&](auto* t) {
                using T = typename std::remove_pointer_t<decltype(t)>::T;
                Num *X, *w;
                if constexpr (std::is_same_v<Num, float>) { X = d_X; w = d_w; }
                else { X = d_Xd; w = d_wd; }
                k_g1_site_packet<Num, true><<<(b.N+3)/4, 128, 4*cfg.packet_scratch()*sizeof(Num)>>>(
                    cfg, b.N, b.atom_sp, b.atom_fr, b.atom_hd, P, G, t, X, w, nullptr, hX, hw, hE, gP);
                launch_dense<Num,true>(b,P,t,hE,gP);
                if constexpr (std::is_same_v<T,SiteD>)
                    if(cfg.site_joint)joint_train<true,Num>(b,P,t,gP);
                constexpr size_t smem = 4*(2*T::P + T::D)*sizeof(Num);
                k_g1_site_features<Num, true><<<(b.N+3)/4, 128, smem>>>(
                    cfg, b.N, b.atom_sp, P, G, t, nullptr, false, hG, gP);
                if constexpr (std::is_same_v<T,SiteD>)
                    ace::run<true>(cfg,b.N,b.atom_sp,P,G,hG,t,reinterpret_cast<Num*>(d_ace),gP);
            });
        }
        auto* ref=reinterpret_cast<site_joint::Reference<Num>*>(d_joint_ref);
        k_g1_s1_atom_bwd<Num><<<(b.N + 127) / 128, 128>>>(
            cfg, b.N, b.atom_sp, b.atom_fr, b.atom_hd, P, G, hE, hX, hw, hG, gP,ref);
        if (ref) {
            joint_train<true,Num>(b,P,ref,gP);
            k_g1_s1_atom_bwd<Num><<<(b.N + 127) / 128, 128>>>(
                cfg,b.N,b.atom_sp,b.atom_fr,b.atom_hd,P,G,hE,hX,hw,hG,gP,ref,true);
            ace::run<true>(cfg,b.N,b.atom_sp,P,G,hG,ref,reinterpret_cast<Num*>(d_ace),gP);
        }
    }

    template <class Launch>
    void dispatch_edges(Launch launch) {
        if (cfg.s1_kind==5) {
            if (cfg.spline_degree==5)
                return launch(std::integral_constant<int,8>{},std::is_same<Real,float>{});
            return launch(std::integral_constant<int,7>{},std::is_same<Real,float>{});
        }
        if (cfg.spline_degree==5)
            return launch(std::integral_constant<int,6>{},std::is_same<Real,float>{});
        if (cfg.spline_knots)
            return launch(std::integral_constant<int,5>{},std::is_same<Real,float>{});
        if constexpr (std::is_same_v<Real, float>) {
            if (cfg.s1_kind==4) return launch(std::integral_constant<int,4>{},std::true_type{});
            if (cfg.s1_kind==3) return launch(std::integral_constant<int,3>{},std::true_type{});
            if (cfg.chemical_mix) return launch(std::true_type{},std::true_type{});
            if (cfg.s1_kind==1 && cfg.s1_regime==1) return launch(std::true_type{},std::false_type{});
        }
        launch(std::false_type{},std::false_type{});
    }
    template <class Launch>
    void dispatch_s2(Launch launch) const {
        auto direct=[&](auto context) { launch(context,std::false_type{}); };
        if constexpr (std::is_same_v<Real,float>) {
            if (cfg.chemical_mix==2) return launch(std::integral_constant<int,0>{},std::true_type{});
            if (cfg.p_dim == 14 && cfg.s1_regime == 1)
                return loup_f::dispatch_pair_context(cfg.pair_kernel(),direct);
        }
        direct(std::integral_constant<int,-1>{});
    }
    template<bool Reverse>
    void compile_s1(const float* p,float* table,float* grad) {
        dim3 grid(cfg.S,cfg.S);
        if (cfg.s1_kind==5)
            k_g1_chemical_table<Reverse,EdgeS1F::RTOT,G1_SPLINE><<<grid,cfg.mix_size()>>>(cfg,p,table,grad);
        else if (cfg.spline_knots)
            k_g1_chemical_table<Reverse,EdgeS1D::RTOT,G1_SPLINE><<<grid,cfg.mix_size()>>>(cfg,p,table,grad);
        else if (cfg.s1_kind==4)
            k_g1_chemical_table<Reverse,EdgeS1E::RTOT><<<grid,cfg.mix_size()>>>(cfg,p,table,grad);
        else if (cfg.s1_kind==3)
            k_g1_chemical_table<Reverse,EdgeS1D::RTOT><<<grid,cfg.mix_size()>>>(cfg,p,table,grad);
        else
            k_g1_chemical_table<Reverse,EdgeS1B::RTOT><<<grid,cfg.mix_size()>>>(cfg,p,table,grad);
    }
    void prepare_s1_table(const Real* P_ptr) {
        if constexpr (std::is_same_v<Real,float>) if (cfg.chemical_mix) {
            // Evaluation-only oracles supply external weights without init().
            if (!d_table) LFG1_CUDA_CHECK(cudaMalloc(&d_table,cfg.mix_rows()*cfg.RTOT*cfg.radial_width()*sizeof(Real)));
            compile_s1<false>(P_ptr,d_table,nullptr);
        }
    }

    void upload_mirap_stats() {
        const size_t count=2*cfg.D_in1;
        if (vocab.mirap_stats.size()!=count) throw std::runtime_error("MIRAP: missing S12 statistics");
        Real stats[2*mirap::Tier<true>::dim];
        std::copy_n(vocab.mirap_stats.begin(),count,stats);
        LFG1_CUDA_CHECK(cudaMemcpy(d_mirap_stats,stats,count*sizeof(Real),cudaMemcpyHostToDevice));
    }

    void compile_mirap(const Real* p) {
        mirap::dispatch(cfg.mirap_m,[&](auto tier) {
            mirap::compile_moments<false,Real,decltype(tier)::value>(cfg.S,p,nullptr,d_table,nullptr);
        });
    }

    // S5 -> S7..S11 -> S12..S15 and the complete pullback. The compiled
    // table is constant for all three calls of a step (including mixed).
    template<class T>
    void eval_mirap(const DevBatch<Real>& b,const Real* p,bool reverse,bool features_only) {
        mirap::dispatch(cfg.mirap_m,[&](auto tier) {
            eval_mirap_tier<T,decltype(tier)::value>(b,p,reverse,features_only);
        });
    }

    template<class T,bool M>
    void eval_mirap_tier(const DevBatch<Real>& b,const Real* p,bool reverse,bool features_only) {
        constexpr bool mixed=std::is_same_v<T,Dual<Real>>;
        const mirap::Layout l(cfg.S,cfg.n_heads,M);
        T* a=reinterpret_cast<T*>(d_G1d);
        T* da=reinterpret_cast<T*>(d_hG1d);
        T* q=reinterpret_cast<T*>(d_mirap_q);
        const Real* u=mixed ? d_u_at : nullptr;
        const Real* U=mixed ? d_U_fr : nullptr;
        mirap::moments<false,T,Real,M>(b,d_table,nullptr,u,U,a,nullptr,nullptr,nullptr);
        mirap::descriptor<false,T,Real,M>(b.N,p+l.desc,a,nullptr,q,nullptr);
        if (features_only) return;
        if constexpr (!mixed) LFG1_CUDA_CHECK(cudaMemsetAsync(d_E,0,b.B*sizeof(Real)));
        const T* de=mixed ? reinterpret_cast<T*>(d_hatEd) : reinterpret_cast<T*>(d_hatE_r);
        mirap::fit<false,T,Real,M>(b.N,b.B,cfg.S,cfg.n_heads,b.atom_sp,b.atom_fr,b.fr_hd,b.fr_ptr,
            p+l.fit,d_mirap_stats,q,mixed ? nullptr : d_E,de,mixed ? d_gP+l.fit : nullptr,
            d_mirap_merged,reinterpret_cast<T*>(d_mirap_tape));
        if (!reverse) return;
        mirap::descriptor<true,T,Real,M>(b.N,p+l.desc,a,da,q,mixed ? d_gP+l.desc : nullptr);
        if constexpr (mixed) {
            LFG1_CUDA_CHECK(cudaMemsetAsync(d_gtable,0,cfg.S*mirap::Tier<M>::coeffs*sizeof(Real)));
            mirap::moments<true,T,Real,M>(b,d_table,d_gtable,u,U,a,da,nullptr,nullptr);
            mirap::compile_moments<true,Real,M>(cfg.S,p,d_gP,d_table,d_gtable);
        } else {
            LFG1_CUDA_CHECK(cudaMemsetAsync(d_F,0,3*b.N*sizeof(Real)));
            LFG1_CUDA_CHECK(cudaMemsetAsync(d_W6,0,6*b.B*sizeof(Real)));
            mirap::moments<true,T,Real,M>(b,d_table,nullptr,nullptr,nullptr,a,da,d_F,d_W6);
        }
    }

    void mirap_primal(const DevBatch<Real>& b,const Real* p,bool reverse,bool features_only) {
        ensure_scratch(b.B,b.N);
        compile_mirap(p);
        eval_mirap<Real>(b,p,reverse,features_only);
    }

    void eval_stage1(const DevBatch<Real>& batch, const Real* P_ptr, bool save_in1, bool features_only) {
        if (cfg.f4) throw std::logic_error("Cavity has no Loup S1 features");
        if (cfg.facto_s) throw std::logic_error("FACTO-S has no Loup site features");
        if (cfg.mirap()) return mirap_primal(batch,P_ptr,false,features_only);
        if (batch.E1) prepare_s1_table(P_ptr);
        eval_prepared_stage1(batch,P_ptr,save_in1,features_only);
    }

    void eval_prepared_stage1(const DevBatch<Real>& batch, const Real* P_ptr, bool save_in1, bool features_only) {
        ensure_scratch(batch.B, batch.N);
        if (save_in1 && !d_in1)
            LFG1_CUDA_CHECK(cudaMalloc(&d_in1, (size_t)cap_N * cfg.D_in1 * sizeof(Real)));
        if (!features_only) LFG1_CUDA_CHECK(cudaMemsetAsync(d_E, 0, (size_t)batch.B * sizeof(Real)));
        LFG1_CUDA_CHECK(cudaMemsetAsync(d_G1, 0, (size_t)batch.N * cfg.M1 * cfg.CG * sizeof(Real)));

        if (batch.E1 > 0)
            dispatch_edges([&](auto fast,auto compiled) {
                k_g1_s1_edge_fwd<Real, decltype(fast)::value, decltype(compiled)::value><<<(batch.E1 + 127) / 128, 128>>>(
                    cfg, batch.E1, batch.e1_i, batch.e1_j, batch.e1_fr, batch.e1_d,
                    batch.atom_sp, batch.fr_hd, P_ptr, nullptr, nullptr, d_G1,d_table);
            });

        relay_train<false,Real,Real>(cfg,batch,P_ptr,d_G1,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr);
        pooled<false>(cfg,batch.N,batch.atom_sp,P_ptr,d_G1);
        compact<false>(cfg,batch.N,batch.atom_sp,P_ptr,d_G1);
        angular::train<false,Real,Real>(cfg,batch,P_ptr,d_G1,nullptr,d_angular,nullptr,nullptr,nullptr,nullptr,nullptr);
        site_forward<Real>(batch, P_ptr, d_G1, save_in1 ? d_in1 : nullptr, d_X, d_w, features_only ? nullptr : d_E);
    }

    // Primal evaluation: computes E[B], F[3*N], W6[6*B] using weights P_ptr (d_P or d_ema)
    void eval_primal(const DevBatch<Real>& batch, const Real* P_ptr, bool need_forces = true, bool save_in1 = false) {
        if (cfg.f4) {
            if (save_in1) throw std::logic_error("Cavity has no Loup S1 features");
            ensure_scratch(batch.B,batch.N);
            return cavity.template packed<false>(batch,P_ptr,nullptr,nullptr,nullptr,nullptr,d_E,d_F,d_W6,need_forces);
        }
        if (cfg.facto_s) {
            if (save_in1) throw std::logic_error("FACTO-S has no Loup site features");
            ensure_scratch(batch.B,batch.N);
            return facto.template packed<false>(batch,P_ptr,nullptr,nullptr,nullptr,nullptr,d_E,d_F,d_W6,need_forces);
        }
        if (cfg.mirap()) return mirap_primal(batch,P_ptr,need_forces,false);
        eval_stage1(batch, P_ptr, save_in1, false);

        Real* packet=transport_packet<false,Real,Real>(cfg,batch,P_ptr,nullptr,nullptr,d_X,d_hG1,
                                                      nullptr,nullptr,nullptr,nullptr);
        // Preserve the energy-addition order when collective or tail terms follow.
        const bool fuse_e2 = need_forces && !cfg.coll_on && !cfg.tail_k;
        if (cfg.pair_energy() && batch.E2 > 0 && !fuse_e2) {
            k_g1_s2_b2p_fwd_bwd<Real><<<(batch.E2 + 127) / 128, 128>>>(
                cfg, batch.E2, false, batch.e2_i, batch.e2_j, batch.e2_fr, batch.e2_d,
                batch.atom_sp, P_ptr, nullptr, nullptr, packet, d_w,
                nullptr, d_E, nullptr, nullptr, nullptr, nullptr, nullptr);
            if (cfg.coll_on) {
                LFG1_CUDA_CHECK(cudaMemsetAsync(d_phi, 0, (size_t)batch.N * sizeof(Real)));
                k_g1_coll_phi_fwd<Real><<<(batch.E2 + 127) / 128, 128>>>(
                    cfg, batch.E2, batch.e2_i, batch.e2_j, batch.e2_fr, batch.e2_d,
                    batch.atom_sp, P_ptr, nullptr, nullptr, d_X, d_phi);
                k_g1_coll_atom<Real><<<(batch.N + 127) / 128, 128>>>(
                    cfg, batch.N, false, batch.atom_sp, batch.atom_fr, P_ptr,
                    d_w, d_phi, nullptr, d_E, nullptr, nullptr, nullptr);
            }
        }
        if (cfg.tail_k > 0 && batch.Et > 0) {
            k_g1_tail_fwd_bwd<Real><<<(batch.Et + 127) / 128, 128>>>(
                cfg, batch.Et, false, batch.et_i, batch.et_j, batch.et_fr, batch.et_d,
                batch.atom_sp, P_ptr, nullptr, nullptr, nullptr, d_E, nullptr, nullptr, nullptr);
        }

        if (!need_forces) {
            if (cfg.message_pass && !cfg.tensor_transport() && batch.E2)
                run_messages<Real,false,Real>(cfg,batch,P_ptr,nullptr,nullptr,d_X,d_w,d_hG1,
                    nullptr,d_E,nullptr,nullptr,nullptr,nullptr,nullptr);
            return;
        }

        // Exact primal backward pass -> F[3*N] and W6[6*B] (ZERO host sync!)
        LFG1_CUDA_CHECK(cudaMemsetAsync(d_F,  0, (size_t)3 * batch.N * sizeof(Real)));
        LFG1_CUDA_CHECK(cudaMemsetAsync(d_W6, 0, (size_t)6 * batch.B * sizeof(Real)));
        if (cfg.p_dim) {
            LFG1_CUDA_CHECK(cudaMemsetAsync(d_hX, 0, (size_t)16 * batch.N * sizeof(Real)));
            LFG1_CUDA_CHECK(cudaMemsetAsync(d_hw, 0, (size_t)batch.N * sizeof(Real)));
        }

        if (cfg.pair_energy() && batch.E2 > 0) {
            if constexpr (std::is_same_v<Real,float>) if (cfg.chemical_mix==2) {
                if (!d_second) LFG1_CUDA_CHECK(cudaMalloc(&d_second,cfg.n_pairs*4*G1_NB*sizeof(Real)));
                k_g1_second_table<false><<<dim3(cfg.S,cfg.S),32>>>(cfg,P_ptr,d_second,nullptr);
            }
            dispatch_s2([&](auto fast,auto compiled) {
                k_g1_s2_b2p_fwd_bwd<Real, decltype(fast)::value, decltype(compiled)::value><<<(batch.E2 + 127) / 128, 128>>>(
                    cfg, batch.E2, true, batch.e2_i, batch.e2_j, batch.e2_fr, batch.e2_d,
                    batch.atom_sp, P_ptr, nullptr, nullptr, packet, d_w,
                    d_hatE_r, fuse_e2 ? d_E : nullptr, d_hX, d_hw, d_F, d_W6, nullptr, d_second);
            });
            if (cfg.coll_on) {
                k_g1_coll_atom<Real><<<(batch.N + 127) / 128, 128>>>(
                    cfg, batch.N, true, batch.atom_sp, batch.atom_fr, P_ptr,
                    d_w, d_phi, d_hatE_r, nullptr, d_hphi, d_hw, nullptr);
                k_g1_coll_edge_bwd<Real><<<(batch.E2 + 127) / 128, 128>>>(
                    cfg, batch.E2, batch.e2_i, batch.e2_j, batch.e2_fr, batch.e2_d,
                    batch.atom_sp, P_ptr, nullptr, nullptr, d_X, d_hphi, d_hX, d_F, d_W6, nullptr);
            }
        }
        if (cfg.tail_k > 0 && batch.Et > 0) {
            k_g1_tail_fwd_bwd<Real><<<(batch.Et + 127) / 128, 128>>>(
                cfg, batch.Et, true, batch.et_i, batch.et_j, batch.et_fr, batch.et_d,
                batch.atom_sp, P_ptr, nullptr, nullptr, d_hatE_r, nullptr, d_F, d_W6, nullptr);
        }
        if (cfg.tensor_transport())
            transport_packet<true,Real,Real>(cfg,batch,P_ptr,nullptr,nullptr,d_X,d_hG1,d_hX,d_F,d_W6,nullptr);
        else if (cfg.message_pass && batch.E2)
            run_messages<Real,true,Real>(cfg,batch,P_ptr,nullptr,nullptr,d_X,d_w,d_hG1,
                d_hatE_r,d_E,d_hX,d_hw,d_F,d_W6,nullptr);
        site_backward<Real>(batch, P_ptr, d_G1, d_hatE_r, d_hX, d_hw, d_hG1, nullptr);
        angular::train<true,Real,Real>(cfg,batch,P_ptr,d_G1,d_hG1,d_angular,nullptr,nullptr,d_F,d_W6,nullptr);
        compact<true>(cfg,batch.N,batch.atom_sp,P_ptr,d_G1,d_hG1);
        pooled<true>(cfg,batch.N,batch.atom_sp,P_ptr,d_G1,d_hG1);
        relay_train<true,Real,Real>(cfg,batch,P_ptr,d_G1,d_hG1,nullptr,nullptr,d_F,d_W6,nullptr);
        if (batch.E1 > 0) {
            dispatch_edges([&](auto fast,auto compiled) {
                k_g1_s1_edge_bwd<Real, decltype(fast)::value, decltype(compiled)::value><<<(batch.E1 + 127) / 128, 128>>>(
                    cfg, batch.E1, batch.e1_i, batch.e1_j, batch.e1_fr, batch.e1_d,
                    batch.atom_sp, batch.fr_hd, P_ptr, nullptr, nullptr, d_hG1, d_F, d_W6, nullptr,d_table,nullptr);
            });
        }
    }

    // Fit Stage-1 invariant standardization stats (mu1, istd1) over a batch of training frames
    void fit_standardization(const DevBatch<Real>& batch) {
        if (cfg.f4) throw std::logic_error("Cavity does not use fitted site statistics");
        if (cfg.facto_s) throw std::logic_error("FACTO-S uses coupled RMS, not standard deviation");
        if (cfg.mirap()) throw std::logic_error("MIRAP uses frozen train-only S12, not standard deviation");
        for (int k = 0; k < G1_MAX_IN1; ++k) { cfg.mu1[k] = 0.0; cfg.istd1[k] = 1.0; }
        eval_stage1(batch, d_P, true, true);
        std::vector<Real> h_in((size_t)batch.N * cfg.D_in1);
        LFG1_CUDA_CHECK(cudaMemcpy(h_in.data(), d_in1, h_in.size() * sizeof(Real), cudaMemcpyDeviceToHost));
        for (int k = 0; k < cfg.D_in1; ++k) {
            double mean = 0.0;
            for (int i = 0; i < batch.N; ++i) mean += (double)h_in[(size_t)i * cfg.D_in1 + k];
            mean /= std::max(1, batch.N);
            double var = 0.0;
            for (int i = 0; i < batch.N; ++i) {
                double d = (double)h_in[(size_t)i * cfg.D_in1 + k] - mean;
                var += d * d;
            }
            double sd = std::sqrt(var / std::max(1, batch.N));
            cfg.mu1[k] = mean;
            cfg.istd1[k] = (sd > 1e-4) ? (1.0 / sd) : 1.0;
        }
    }

    // Chunked standardization fit (handles 1,000+ frames without large VRAM scratch!)
    void fit_standardization_frames(const std::vector<Frame>& frames, int chunk_sz = 32) {
        if (cfg.f4) throw std::logic_error("Cavity does not use fitted site statistics");
        if (cfg.facto_s) throw std::logic_error("FACTO-S uses coupled RMS, not standard deviation");
        if (cfg.mirap()) throw std::logic_error("MIRAP uses frozen train-only S12, not standard deviation");
        for (int k = 0; k < G1_MAX_IN1; ++k) { cfg.mu1[k] = 0.0; cfg.istd1[k] = 1.0; }
        if (frames.empty()) return;
        DevBatch<Real> chunk;
        std::vector<double> sum(cfg.D_in1, 0.0), sum2(cfg.D_in1, 0.0);
        size_t n_tot = 0;
        std::vector<Real> h_in;
        std::vector<const Frame*> ptrs;
        ptrs.reserve(chunk_sz);
        // Weights cannot change within the statistics pass. Do not retain
        // this assumption across training updates, loads or EMA evaluation.
        bool prepared=false;
        for (size_t b = 0; b < frames.size();) {
            ptrs.clear();
            int atoms=0;
            do {
                atoms+=frames[b].n;
                ptrs.push_back(&frames[b++]);
            } while (b<frames.size() && ptrs.size()<size_t(chunk_sz) && atoms+frames[b].n<=4096);
            chunk.template upload<true>(ptrs, vocab);
            if (!prepared && chunk.E1) {
                prepare_s1_table(d_P);
                prepared=true;
            }
            eval_prepared_stage1(chunk, d_P, true, true);
            h_in.resize((size_t)chunk.N * cfg.D_in1);
            LFG1_CUDA_CHECK(cudaMemcpy(h_in.data(), d_in1, h_in.size() * sizeof(Real), cudaMemcpyDeviceToHost));
            for (int i = 0; i < chunk.N; ++i) {
                for (int k = 0; k < cfg.D_in1; ++k) {
                    double v = (double)h_in[(size_t)i * cfg.D_in1 + k];
                    sum[k] += v;
                    sum2[k] += v * v;
                }
            }
            n_tot += (size_t)chunk.N;
        }
        for (int k = 0; k < cfg.D_in1; ++k) {
            double mean = sum[k] / std::max<size_t>(1, n_tot);
            double var = std::max(0.0, sum2[k] / std::max<size_t>(1, n_tot) - mean * mean);
            double sd = std::sqrt(var);
            cfg.mu1[k] = mean;
            cfg.istd1[k] = (sd > 1e-4) ? (1.0 / sd) : 1.0;
        }
    }

    // Zero-sync async forward + loss + reverse-over-forward Dual<Real> parameter gradients!
    // If loss_accum_ptr != nullptr, accumulates batch loss into *loss_accum_ptr on GPU without host sync!
    void forward_backward_loss_async(
        const DevBatch<Real>& batch, Real wE, Real wF, Real wS,
        bool zero_grad = true, double* loss_accum_ptr = nullptr)
    {
        if (cfg.f4) {
            ensure_scratch(batch.B,batch.N);
            cavity.template packed<false>(batch,d_P,nullptr,nullptr,nullptr,nullptr,d_E,d_F,d_W6,true,true);
        } else if (cfg.facto_s) {
            ensure_scratch(batch.B,batch.N);
            facto.template packed<false>(batch,d_P,nullptr,nullptr,nullptr,nullptr,d_E,d_F,d_W6,true,true);
        } else eval_primal(batch, d_P, true, false);

        double* lp = loss_accum_ptr ? loss_accum_ptr : d_loss;
        if (!loss_accum_ptr) LFG1_CUDA_CHECK(cudaMemsetAsync(d_loss, 0, sizeof(double)));
        int n_thr = std::max(batch.B, batch.N);
        k_g1_loss_and_seeds<Real><<<(n_thr + 127) / 128, 128>>>(
            batch.B, batch.N, wE, wF, wS,
            batch.fr_n, batch.fr_hasE, batch.fr_hasF, batch.fr_hasS,
            batch.fr_w, batch.fr_vol, d_E, batch.fr_Eref, d_W6, batch.fr_Sref,
            batch.atom_fr, d_F, batch.at_Fref, lp, d_hatEd, d_u_at, d_U_fr, force_sites, force_huber, pressure_huber,
            batch.fr_hd, delta_head, center_weight, objective, batch.labels());

        if (zero_grad) LFG1_CUDA_CHECK(cudaMemsetAsync(d_gP, 0, (size_t)cfg.off.total * sizeof(Real)));
        if (cfg.f4) return cavity.template packed<true>(batch,d_P,d_gP,d_hatEd,d_u_at,d_U_fr,d_E,d_F,d_W6,true);
        if (cfg.facto_s) return facto.template packed<true>(batch,d_P,d_gP,d_hatEd,d_u_at,d_U_fr,d_E,d_F,d_W6,true);
        if (cfg.mirap()) return eval_mirap<Dual<Real>>(batch,d_P,true,false);

        LFG1_CUDA_CHECK(cudaMemsetAsync(d_G1d,  0, (size_t)batch.N * cfg.M1 * cfg.CG * sizeof(Dual<Real>)));
        if (batch.E1 > 0)
            dispatch_edges([&](auto fast,auto compiled) {
                k_g1_s1_edge_fwd<Dual<Real>, decltype(fast)::value, decltype(compiled)::value><<<(batch.E1 + 127) / 128, 128>>>(
                    cfg, batch.E1, batch.e1_i, batch.e1_j, batch.e1_fr, batch.e1_d,
                    batch.atom_sp, batch.fr_hd, d_P, d_u_at, d_U_fr, d_G1d,d_table);
            });
        relay_train<false,Dual<Real>,Real>(cfg,batch,d_P,d_G1d,nullptr,d_u_at,d_U_fr,nullptr,nullptr,nullptr);
        pooled<false>(cfg,batch.N,batch.atom_sp,d_P,d_G1d);
        compact<false>(cfg,batch.N,batch.atom_sp,d_P,d_G1d);
        angular::train<false,Dual<Real>,Real>(cfg,batch,d_P,d_G1d,nullptr,d_angular,d_u_at,d_U_fr,nullptr,nullptr,nullptr);
        // The split reverse also consumes its hidden-state tape on edgeless batches.
        if (d_site || d_joint_ref || (cfg.p_dim > 0 && batch.E2 > 0))
            site_forward<Dual<Real>>(batch, d_P, d_G1d, nullptr, d_Xd, d_wd, nullptr);
        if (cfg.p_dim > 0 && cfg.coll_on && batch.E2 > 0) {
            LFG1_CUDA_CHECK(cudaMemsetAsync(d_phid, 0, (size_t)batch.N * sizeof(Dual<Real>)));
            k_g1_coll_phi_fwd<Dual<Real>><<<(batch.E2 + 127) / 128, 128>>>(
                cfg, batch.E2, batch.e2_i, batch.e2_j, batch.e2_fr, batch.e2_d,
                batch.atom_sp, d_P, d_u_at, d_U_fr, d_Xd, d_phid);
        }

        if (cfg.p_dim) {
            LFG1_CUDA_CHECK(cudaMemsetAsync(d_hXd, 0, (size_t)16 * batch.N * sizeof(Dual<Real>)));
            LFG1_CUDA_CHECK(cudaMemsetAsync(d_hwd, 0, (size_t)batch.N * sizeof(Dual<Real>)));
        }
        if (cfg.pair_energy() && batch.E2 > 0) {
            auto* packet=transport_packet<false,Dual<Real>,Real>(cfg,batch,d_P,d_u_at,d_U_fr,
                d_Xd,d_hG1d,nullptr,nullptr,nullptr,nullptr);
            if constexpr (std::is_same_v<Real,float>) if (cfg.chemical_mix==2) {
                size_t bytes=cfg.n_pairs*4*G1_NB*sizeof(Real);
                if (!d_gsecond) LFG1_CUDA_CHECK(cudaMalloc(&d_gsecond,bytes));
                LFG1_CUDA_CHECK(cudaMemsetAsync(d_gsecond,0,bytes));
            }
            auto launch_s2 = [&](auto p14,auto compiled) {
                k_g1_s2_b2p_fwd_bwd<Dual<Real>, decltype(p14)::value, decltype(compiled)::value><<<(batch.E2 + 127) / 128, 128>>>(
                    cfg, batch.E2, true, batch.e2_i, batch.e2_j, batch.e2_fr, batch.e2_d,
                    batch.atom_sp, d_P, d_u_at, d_U_fr, packet, d_wd,
                    d_hatEd, nullptr, d_hXd, d_hwd, nullptr, nullptr, d_gP,d_second,d_gsecond);
            };
            dispatch_s2(launch_s2);
            if constexpr (std::is_same_v<Real,float>) if (cfg.chemical_mix==2)
                k_g1_second_table<true><<<dim3(cfg.S,cfg.S),32>>>(cfg,d_P,d_gsecond,d_gP);
            if (cfg.coll_on) {
                k_g1_coll_atom<Dual<Real>><<<(batch.N + 127) / 128, 128>>>(
                    cfg, batch.N, true, batch.atom_sp, batch.atom_fr, d_P,
                    d_wd, d_phid, d_hatEd, nullptr, d_hphid, d_hwd, d_gP);
                k_g1_coll_edge_bwd<Dual<Real>><<<(batch.E2 + 127) / 128, 128>>>(
                    cfg, batch.E2, batch.e2_i, batch.e2_j, batch.e2_fr, batch.e2_d,
                    batch.atom_sp, d_P, d_u_at, d_U_fr, d_Xd, d_hphid, d_hXd, nullptr, nullptr, d_gP);
            }
        }
        if (cfg.tail_k > 0 && batch.Et > 0) {
            k_g1_tail_fwd_bwd<Dual<Real>><<<(batch.Et + 127) / 128, 128>>>(
                cfg, batch.Et, true, batch.et_i, batch.et_j, batch.et_fr, batch.et_d,
                batch.atom_sp, d_P, d_u_at, d_U_fr, d_hatEd, nullptr, nullptr, nullptr, d_gP);
        }
        if (cfg.tensor_transport())
            transport_packet<true,Dual<Real>,Real>(cfg,batch,d_P,d_u_at,d_U_fr,d_Xd,d_hG1d,
                                                   d_hXd,nullptr,nullptr,d_gP);
        else if (cfg.message_pass && batch.E2)
            run_messages<Dual<Real>,true,Real>(cfg,batch,d_P,d_u_at,d_U_fr,d_Xd,d_wd,d_hG1d,
                d_hatEd,nullptr,d_hXd,d_hwd,nullptr,nullptr,d_gP);
        site_backward<Dual<Real>>(batch, d_P, d_G1d, d_hatEd, d_hXd, d_hwd, d_hG1d, d_gP);
        if (batch.E1 > 0 && !cfg.freeze_s1) {
            angular::train<true,Dual<Real>,Real>(cfg,batch,d_P,d_G1d,d_hG1d,d_angular,d_u_at,d_U_fr,nullptr,nullptr,d_gP);
            compact<true>(cfg,batch.N,batch.atom_sp,d_P,d_G1d,d_hG1d,d_gP);
            pooled<true>(cfg,batch.N,batch.atom_sp,d_P,d_G1d,d_hG1d,d_gP);
            relay_train<true,Dual<Real>,Real>(cfg,batch,d_P,d_G1d,d_hG1d,d_u_at,d_U_fr,nullptr,nullptr,d_gP);
            // Resume can unfreeze a stored trunk after init. Allocate its
            // table adjoint only on the first unfrozen training batch.
            if (d_table) {
                size_t bytes=cfg.mix_rows()*cfg.RTOT*cfg.radial_width()*sizeof(Real);
                if (!d_gtable) LFG1_CUDA_CHECK(cudaMalloc(&d_gtable,bytes));
                LFG1_CUDA_CHECK(cudaMemsetAsync(d_gtable,0,bytes));
            }
            dispatch_edges([&](auto fast,auto compiled) {
                k_g1_s1_edge_bwd<Dual<Real>, decltype(fast)::value, decltype(compiled)::value><<<(batch.E1 + 127) / 128, 128>>>(
                    cfg, batch.E1, batch.e1_i, batch.e1_j, batch.e1_fr, batch.e1_d,
                    batch.atom_sp, batch.fr_hd, d_P, d_u_at, d_U_fr, d_hG1d, nullptr, nullptr, d_gP,d_table,d_gtable);
            });
            if constexpr (std::is_same_v<Real,float>) if (cfg.chemical_mix)
                compile_s1<true>(d_P,d_gtable,d_gP);
        }
    }

    double forward_backward_loss(const DevBatch<Real>& batch, Real wE, Real wF, Real wS, bool zero_grad = true) {
        forward_backward_loss_async(batch, wE, wF, wS, zero_grad, nullptr);
        double h_loss = 0.0;
        LFG1_CUDA_CHECK(cudaMemcpy(&h_loss, d_loss, sizeof(double), cudaMemcpyDeviceToHost));
        return h_loss;
    }

    // ---- Shared named binary checkpoints. V4 has V3 layout but a new PES. ----
    struct CkptData {
        LoupFConfig cfg{};
        Vocab vocab;
        std::vector<double> dP, dE;
    };

    static bool read_ckpt_file(const std::string& path, CkptData& out, std::string* err_out = nullptr) {
        auto fail = [&](const std::string& m) -> bool { if (err_out) *err_out = m; return false; };
        FILE* fp = std::fopen(path.c_str(), "rb");
        if (!fp) return fail("ckpt: cannot open " + path);
        auto close_fail = [&](const std::string& m) -> bool { std::fclose(fp); return fail(m); };

        char magic[8] = {};
        uint32_t ver = 0, csz = 0;
        if (std::fread(magic, 1, 8, fp) != 8 || std::fread(&ver, sizeof(uint32_t), 1, fp) != 1 ||
            !((ver == 3 && std::memcmp(magic, "LOUPFV3", 8) == 0) ||
              (ver == 4 && std::memcmp(magic, "LOUPFV4", 8) == 0) ||
              (ver == 5 && std::memcmp(magic, "LOUPFV5", 8) == 0) ||
              (ver == 6 && std::memcmp(magic, "LOUPFV6", 8) == 0) ||
              (ver == 7 && std::memcmp(magic, "LOUPFV7", 8) == 0) ||
              (ver == 8 && std::memcmp(magic, "LOUPFV8", 8) == 0) ||
              (ver == 9 && std::memcmp(magic, "LOUPFV9", 8) == 0) ||
              (ver == 10 && std::memcmp(magic, "LOUPFV10", 8) == 0) ||
              (ver == 11 && std::memcmp(magic, "LOUPFV11", 8) == 0) ||
              (ver == 12 && std::memcmp(magic, "LOUPFV12", 8) == 0) ||
              (ver == 13 && std::memcmp(magic, "LOUPFV13", 8) == 0) ||
              (ver == 14 && std::memcmp(magic, "LOUPFV14", 8) == 0) ||
              (ver == 15 && std::memcmp(magic, "LOUPFV15", 8) == 0) ||
              (ver == 16 && std::memcmp(magic, "LOUPFV16", 8) == 0) ||
              (ver == 17 && std::memcmp(magic, "LOUPFV17", 8) == 0) ||
              (ver == 18 && std::memcmp(magic, "LOUPFV18", 8) == 0) ||
              (ver == 19 && std::memcmp(magic, "LOUPFV19", 8) == 0) ||
              (ver == 20 && std::memcmp(magic, "LOUPFV20", 8) == 0) ||
              (ver == 21 && std::memcmp(magic, "LOUPFV21", 8) == 0) ||
              (ver == 22 && std::memcmp(magic, "LOUPFV22", 8) == 0) ||
              (ver == 23 && std::memcmp(magic, "LOUPFV23", 8) == 0) ||
              (ver == 24 && std::memcmp(magic, "LOUPFV24", 8) == 0) ||
              (ver == 25 && std::memcmp(magic, "LOUPFV25", 8) == 0) ||
              (ver == 26 && std::memcmp(magic, "LOUPFV26", 8) == 0) ||
              (ver == 27 && std::memcmp(magic, "LOUPFV27", 8) == 0) ||
              (ver == 28 && std::memcmp(magic, "LOUPFV28", 8) == 0) ||
              (ver == 29 && std::memcmp(magic, "LOUPFV29", 8) == 0) ||
              (ver == 30 && std::memcmp(magic, "LOUPFV30", 8) == 0) ||
              (ver == 31 && std::memcmp(magic, "LOUPFV31", 8) == 0) ||
              (ver == 32 && std::memcmp(magic, "LOUPFV32", 8) == 0) ||
              (ver == 33 && std::memcmp(magic, "LOUPFV33", 8) == 0) ||
              (ver == 34 && std::memcmp(magic, "LOUPFV34", 8) == 0) ||
              (ver == 35 && std::memcmp(magic, "LOUPFV35", 8) == 0) ||
              (ver == 36 && std::memcmp(magic, "LOUPFV36", 8) == 0) ||
              (ver == 37 && std::memcmp(magic, "LOUPFV37", 8) == 0) ||
              (ver == 38 && std::memcmp(magic, "LOUPFV38", 8) == 0) ||
              (ver == 39 && std::memcmp(magic, "LOUPFV39", 8) == 0) ||
              (ver == 40 && std::memcmp(magic, "LOUPFV40", 8) == 0) ||
              (ver == 41 && std::memcmp(magic, "LOUPFV41", 8) == 0) ||
              (ver == 42 && std::memcmp(magic, "LOUPFV42", 8) == 0) ||
              (ver == 43 && std::memcmp(magic, "LOUPFV43", 8) == 0) ||
              (ver == 44 && std::memcmp(magic, "LOUPFV44", 8) == 0) ||
              (ver == 45 && std::memcmp(magic, "LOUPFV45", 8) == 0) ||
              (ver == 46 && std::memcmp(magic, "LOUPFV46", 8) == 0) ||
              (ver == 47 && std::memcmp(magic, "LOUPFV47", 8) == 0) ||
              (ver == 48 && std::memcmp(magic, "LOUPFV48", 8) == 0) ||
              (ver == 49 && std::memcmp(magic, "LOUPFV49", 8) == 0)))
            return close_fail("ckpt: unsupported version in " + path);
        const size_t expected = LoupFConfig::checkpoint_size(ver);
        if (std::fread(&csz, sizeof(uint32_t), 1, fp) != 1 || csz != expected)
            return close_fail("ckpt: config struct size mismatch in " + path);

        LoupFConfig lc{};
        if (std::fread(&lc, csz, 1, fp) != 1)
            return close_fail("ckpt: truncated config in " + path);
        if (ver == 15 && lc.cutoff_order != 4)
            return close_fail("ckpt: invalid C4 cutoff order in " + path);
        if ((ver==49 && !lc.valid_f4()) || (ver<49 && lc.s1_kind==8))
            return close_fail("ckpt: invalid Cavity architecture in " + path);
        if ((ver==48 && !lc.valid_facto()) || (ver<48 && lc.s1_kind==7))
            return close_fail("ckpt: invalid FACTO-S architecture in " + path);
        if ((ver==46 || ver==47) && !lc.valid_mirap())
            return close_fail("ckpt: invalid MIRAP architecture in " + path);
        if ((ver==44 || ver==45) && (lc.ace_backbone!=1 || lc.ace_high!=(ver==45) || !lc.valid_site_joint()))
            return close_fail("ckpt: invalid ACE backbone layout in " + path);
        if (ver == 43 && !lc.valid_angular())
            return close_fail("ckpt: invalid pre-Gram angular layout in " + path);
        if (ver == 42 && !lc.valid_site_joint())
            return close_fail("ckpt: invalid pre-site joint layout in " + path);
        if ((ver == 40 || ver == 41) && !lc.valid_joint())
            return close_fail("ckpt: invalid P14 joint layout in " + path);
        if (ver == 39 && !lc.valid_matrix())
            return close_fail("ckpt: invalid S1-D matrix depth or layout in " + path);
        if (ver == 38 && (lc.s1_kind!=5 || !lc.valid_spline()))
            return close_fail("ckpt: invalid S1-F block Gram in " + path);
        if (ver == 37 && (lc.spline_degree!=5 || !lc.valid_spline() ||
                          (lc.packet_gates && !lc.valid_packet_gates())))
            return close_fail("ckpt: invalid S1-D quintic spline in " + path);
        if (ver == 36 && !lc.valid_packet_gates())
            return close_fail("ckpt: invalid S1-D packet gates in " + path);
        if (ver == 35 && !lc.valid_spline())
            return close_fail("ckpt: invalid S1-D cubic spline in " + path);
        if (ver == 34 && !lc.valid_rotation())
            return close_fail("ckpt: invalid S1-D channel rotation in " + path);
        if (ver == 33 && (!lc.split_transport() || !lc.wide_transport() || !lc.valid_wide() ||
                          (lc.shell_phase && !lc.valid_shell_phase()) || (lc.site_rank && !lc.valid_site_rank())))
            return close_fail("ckpt: invalid S1-D split transport in " + path);
        if (ver == 32 && (!lc.valid_shell_phase() || (lc.site_rank && !lc.valid_site_rank())))
            return close_fail("ckpt: invalid S1-D pair support in " + path);
        if (ver == 31 && (!lc.field_energy() || !lc.wide_transport() || !lc.valid_wide() ||
                          (lc.site_rank && !lc.valid_site_rank())))
            return close_fail("ckpt: invalid S1-D field energy in " + path);
        if (ver == 30 && !lc.valid_site_rank())
            return close_fail("ckpt: invalid elemental site rank in " + path);
        if (ver == 29 && !lc.valid_shell_phase())
            return close_fail("ckpt: invalid S1-D shell phase in " + path);
        if (ver == 28 && (!lc.wide_transport() || !lc.valid_wide()))
            return close_fail("ckpt: invalid S1-D transport in " + path);
        if (ver == 27 && !lc.valid_tensor_rank())
            return close_fail("ckpt: invalid S1-D tensor rank in " + path);
        if (ver == 26 && !lc.valid_relay())
            return close_fail("ckpt: invalid S1-D Relay in " + path);
        if ((ver == 24 || ver == 25) && !lc.valid_wide())
            return close_fail("ckpt: invalid wide moment layout in " + path);
        if (ver == 23 && (!lc.free_pairs() || lc.tensor_norm || !lc.valid_mix()))
            return close_fail("ckpt: invalid directed filters in " + path);
        if (ver == 22 && (lc.chemical_mix!=5 || lc.tensor_norm || !lc.valid_mix()))
            return close_fail("ckpt: invalid chemical roles in " + path);
        if (ver == 21 && !lc.valid_tensor_norm())
            return close_fail("ckpt: invalid tensor normalization in " + path);
        if ((ver == 19 || ver == 20) &&
            (lc.chemical_mix!=4 || !lc.valid_mix() || bool(lc.message_pass)!=(ver==20)))
            return close_fail("ckpt: invalid asymmetric chemical matrix in " + path);
        if (ver == 18 && !lc.valid_compression())
            return close_fail("ckpt: invalid invariant compression in " + path);
        if (ver >= 14 && ver <= 17 && (!lc.valid_mix() || lc.chemical_mix!=(ver==17 ? 3 : ver==16 ? 2 : 1)))
            return close_fail("ckpt: invalid chemical radial matrix in " + path);
        if (ver == 13 && (!lc.valid_message_pass() || lc.refine || (lc.ordered && !lc.valid_ordered())))
            return close_fail("ckpt: invalid joint radial bank in " + path);
        if ((ver == 11 || ver == 12) && !lc.valid_ordered())
            return close_fail("ckpt: invalid ordered chemical factors in " + path);
        if (ver == 10 && !lc.valid_refine())
            return close_fail("ckpt: invalid local refinement in " + path);
        if (ver == 9 && !lc.valid_message_pass())
            return close_fail("ckpt: invalid message readout in " + path);
        if (ver == 8 && !lc.valid_pair_context())
            return close_fail("ckpt: invalid reciprocal pair context in " + path);
        if (ver == 7 && !lc.valid_extra_gaunt())
            return close_fail("ckpt: invalid cross-radial layout in " + path);
        if (ver == 6 && (lc.overlap_bank != 1 || lc.private_width || lc.H1 != 64))
            return close_fail("ckpt: invalid overlap bank layout in " + path);
        if (ver == 5 && (lc.private_width != 16 || lc.H1 != 64))
            return close_fail("ckpt: invalid element-private layout in " + path);
        if (lc.zbl_on < 0 || lc.zbl_on > (ver>=48 ? 4 : ver>=46 ? 3 : 2) ||
            (ver<46 && lc.s1_kind==6) || std::memcmp(magic,lc.checkpoint_magic(),8))
            return close_fail("ckpt: ZBL mode/version mismatch in " + path);
        if (lc.S < 1 || lc.S > G1_MAX_SP || lc.n_heads < 1 || lc.n_heads > G1_MAX_HEADS || lc.off.total <= 0)
            return close_fail("ckpt: invalid dimensions in " + path);

        // Recompute layout to validate stored offsets match exact config
        LoupFConfig check_cfg = lc;
        check_cfg.finalize_layout();
        if (std::memcmp(&check_cfg.off,&lc.off,sizeof(lc.off)) ||
            std::memcmp(&check_cfg.CG,&lc.CG,offsetof(LoupFConfig,mu1)-offsetof(LoupFConfig,CG)))
            return close_fail("ckpt: corrupted offset table in " + path);

        Vocab lv;
        for (int s = 0; s < lc.S; ++s) {
            if (lc.sp_z[s] < 1 || lc.sp_z[s] > MAX_Z || lc.sp_lmax[s] < 2 || lc.sp_lmax[s] > 4)
                return close_fail("ckpt: invalid species metadata in " + path);
            lv.get_or_add_z(lc.sp_z[s], lc.sp_lmax[s]);
        }
        int nh = 0;
        if (std::fread(&nh, sizeof(int), 1, fp) != 1 || nh != lc.n_heads)
            return close_fail("ckpt: head count mismatch in " + path);
        for (int h = 0; h < nh; ++h) {
            uint32_t nlen = 0;
            double hw = 1.0;
            if (std::fread(&nlen, sizeof(uint32_t), 1, fp) != 1 || nlen == 0 || nlen > 4096)
                return close_fail("ckpt: invalid head name length in " + path);
            std::string hname(nlen, '\0');
            if (std::fread(&hname[0], 1, nlen, fp) != nlen)
                return close_fail("ckpt: truncated head name in " + path);
            if (std::fread(&hw, sizeof(double), 1, fp) != 1 || !std::isfinite(hw))
                return close_fail("ckpt: truncated head weight in " + path);
            lv.get_or_add_head(hname, hw);
        }
        int ne0 = 0;
        if (std::fread(&ne0, sizeof(int), 1, fp) != 1 || ne0 < 0 || ne0 > nh * lc.S)
            return close_fail("ckpt: invalid e0 length in " + path);
        lv.e0.resize(ne0);
        if (ne0 > 0 && std::fread(lv.e0.data(), sizeof(double), ne0, fp) != (size_t)ne0)
            return close_fail("ckpt: truncated e0 in " + path);

        if (lc.mirap() || lc.facto_s || lc.f4) {
            if (lv.S!=lc.S || lv.n_heads!=nh || ne0!=nh*lc.S ||
                (!lc.f4 && !std::all_of(lv.sp_lmax.begin(),lv.sp_lmax.end(),[&](int l){return l==(lc.mirap_s?3:4);})) ||
                !std::all_of(lv.e0.begin(),lv.e0.end(),[](double x){return std::isfinite(x);}))
                return close_fail("ckpt: invalid standalone vocabulary in " + path);
        }
        if (lc.mirap()) {
            const size_t count=2*lc.D_in1;
            lv.mirap_stats.resize(count);
            if (std::fread(lv.mirap_stats.data(),sizeof(double),count,fp)!=count)
                return close_fail("ckpt: truncated S12 statistics in " + path);
            for (size_t i=0;i<count;++i) {
                double x=lv.mirap_stats[i];
                if (!std::isfinite(float(x)) || (i>=size_t(lc.D_in1) && !(float(x)>0)))
                    return close_fail("ckpt: invalid S12 statistics in " + path);
            }
        }

        int n_params = 0;
        if (std::fread(&n_params, sizeof(int), 1, fp) != 1 || n_params != lc.off.total)
            return close_fail("ckpt: param count mismatch in " + path);
        out.dP.resize(n_params);
        out.dE.resize(n_params);
        if (std::fread(out.dP.data(), sizeof(double), n_params, fp) != (size_t)n_params ||
            std::fread(out.dE.data(), sizeof(double), n_params, fp) != (size_t)n_params)
            return close_fail("ckpt: truncated weights in " + path);
        for (int k = 0; k < n_params; ++k) {
            if (!std::isfinite(out.dP[k]) || !std::isfinite(out.dE[k]))
                return close_fail("ckpt: non-finite weights in " + path);
        }
        if ((lc.mirap() || lc.facto_s || lc.f4) && std::fgetc(fp)!=EOF) return close_fail("ckpt: trailing standalone data in " + path);
        std::fclose(fp);
        out.cfg = lc;
        out.vocab = std::move(lv);
        return true;
    }

    bool save_ckpt(const std::string& path) const {
        if (cfg.zbl_on < 0 || cfg.zbl_on > (cfg.facto_s || cfg.f4 ? 4 : cfg.mirap() ? 3 : 2)) return false;
        if (cfg.f4 && (!cfg.valid_f4() || !vocab.mirap_stats.empty())) return false;
        if (cfg.facto_s && (!cfg.valid_facto() || !vocab.mirap_stats.empty())) return false;
        if (cfg.mirap() && (!cfg.valid_mirap() || vocab.mirap_stats.size()!=size_t(2*cfg.D_in1))) return false;
        FILE* fp = std::fopen(path.c_str(), "wb");
        if (!fp) return false;
        auto wr = [&](const void* ptr, size_t sz, size_t cnt) -> bool {
            return std::fwrite(ptr, sz, cnt, fp) == cnt;
        };
        const char* magic = cfg.checkpoint_magic();
        // checkpoint_magic() returns a terminated literal even when all
        // eight bytes on disk are occupied. Keep one version decision tree.
        uint32_t ver = std::strtoul(magic + sizeof("LOUPFV") - 1, nullptr, 10);
        uint32_t csz = LoupFConfig::checkpoint_size(ver);
        bool ok = wr(magic, 1, 8) && wr(&ver, sizeof(uint32_t), 1) && wr(&csz, sizeof(uint32_t), 1)
               && wr(&cfg, csz, 1);
        int nh = vocab.n_heads;
        ok = ok && wr(&nh, sizeof(int), 1);
        for (int h = 0; h < nh && ok; ++h) {
            uint32_t nlen = (uint32_t)vocab.head_names[h].size();
            double hw = (h < (int)vocab.head_weights.size()) ? vocab.head_weights[h] : 1.0;
            ok = wr(&nlen, sizeof(uint32_t), 1)
              && wr(vocab.head_names[h].data(), 1, nlen)
              && wr(&hw, sizeof(double), 1);
        }
        int ne0 = (int)vocab.e0.size();
        ok = ok && wr(&ne0, sizeof(int), 1);
        if (ne0 > 0) ok = ok && wr(vocab.e0.data(), sizeof(double), ne0);
        if (cfg.mirap()) ok = ok && wr(vocab.mirap_stats.data(),sizeof(double),vocab.mirap_stats.size());

        std::vector<Real> hP(cfg.off.total), hE(cfg.off.total);
        LFG1_CUDA_CHECK(cudaMemcpy(hP.data(), d_P, (size_t)cfg.off.total * sizeof(Real), cudaMemcpyDeviceToHost));
        LFG1_CUDA_CHECK(cudaMemcpy(hE.data(), d_ema, (size_t)cfg.off.total * sizeof(Real), cudaMemcpyDeviceToHost));
        std::vector<double> dP(cfg.off.total), dE(cfg.off.total);
        for (int k = 0; k < cfg.off.total; ++k) { dP[k] = (double)hP[k]; dE[k] = (double)hE[k]; }
        int np = cfg.off.total;
        ok = ok && wr(&np, sizeof(int), 1) && wr(dP.data(), sizeof(double), np) && wr(dE.data(), sizeof(double), np);
        if (std::fclose(fp) != 0) ok = false;
        return ok;
    }

    bool load_ckpt(const std::string& path, std::string* err_out = nullptr, const uint64_t* initial_seed = nullptr,
                   bool grow_high = false, bool fresh_mirap = false, bool medium = false, bool fresh_facto = false,
                   int fresh_f4 = 0) {
        CkptData ck;
        if (!read_ckpt_file(path, ck, err_out)) return false;
        if (initial_seed) {
            // The paired G recipe initializes in FP32 with 0.1 pair noise.
            // Verify every live and EMA weight, not a few sentinel gains.
            auto initial=[&]() {
                auto p=LoupFModel<float>::initial_weights(ck.cfg,*initial_seed,0.1);
                return std::equal(p.begin(),p.end(),ck.dP.begin(),ck.dP.end());
            };
            if (!ck.cfg.valid_site_joint() || ck.cfg.ace_backbone || ck.cfg.freeze_s1 ||
                ck.dP!=ck.dE || !initial()) {
                if(err_out)*err_out=fresh_f4 ? "Cavity requires unfrozen V42 epoch-zero metadata and matching seed" :
                    fresh_facto ? "FACTO-S requires unfrozen V42 epoch-zero metadata and matching seed" :
                    fresh_mirap ? "MIRAP requires unfrozen V42 epoch-zero metadata and matching seed" :
                    "ACE growth needs the original unfrozen V42 epoch-zero weights and matching seed";
                return false;
            }
            if (fresh_mirap || fresh_facto || fresh_f4) {
                auto& v=ck.vocab;
                if (grow_high || (fresh_f4 && (fresh_mirap || fresh_facto || medium || fresh_f4<1 || fresh_f4>8)) ||
                    (fresh_facto && (fresh_mirap || medium)) || v.S!=ck.cfg.S || v.n_heads!=ck.cfg.n_heads ||
                    int(v.e0.size())!=v.S*v.n_heads ||
                    !std::all_of(v.e0.begin(),v.e0.end(),[](double x){return std::isfinite(x);})) {
                    if (err_out) *err_out="Standalone: incomplete G vocabulary or incompatible growth";
                    return false;
                }
                if (fresh_f4) {
                    init(LoupFConfig::f4_config(v,fresh_f4),v,*initial_seed);
                    return true;
                }
                if (fresh_facto) {
                    std::fill(v.sp_lmax.begin(),v.sp_lmax.end(),4);
                    init(LoupFConfig::facto_config(v),v,*initial_seed);
                    return true;
                }
                const auto c=LoupFConfig::mirap_config(v,medium);
                std::fill(v.sp_lmax.begin(),v.sp_lmax.end(),medium?4:3);
                v.mirap_stats.resize(2*c.D_in1);
                std::fill(v.mirap_stats.begin()+c.D_in1,v.mirap_stats.end(),1.);
                init(c,v,*initial_seed);
                return true;
            }
            ck.cfg.ace_backbone=1;
            ck.cfg.ace_high=grow_high;
            ck.cfg.off.total+=ck.cfg.ace_size()+ck.cfg.high_size();
        }
        allocate_model(ck.cfg,ck.vocab);
        cfg = ck.cfg; // restore exact mu1/istd1/scale
        std::vector<Real> hP(cfg.off.total), hE(cfg.off.total);
        std::copy(ck.dP.begin(),ck.dP.end(),hP.begin());
        std::copy(ck.dE.begin(),ck.dE.end(),hE.begin());
        if (initial_seed) {
            init_ace_roles(cfg,hP.data(),*initial_seed);
            // Value-initialization leaves both global mixers exactly zero.
            std::copy(hP.begin()+cfg.ace_offset(),hP.end(),hE.begin()+cfg.ace_offset());
        }
        LFG1_CUDA_CHECK(cudaMemcpy(d_P,   hP.data(), (size_t)cfg.off.total * sizeof(Real), cudaMemcpyHostToDevice));
        LFG1_CUDA_CHECK(cudaMemcpy(d_ema, hE.data(), (size_t)cfg.off.total * sizeof(Real), cudaMemcpyHostToDevice));
        return true;
    }

    // ---- Stage-B Hybrid Transfer: strict named & compatibility-checked trunk transfer ----
    // - Rejects mismatched Stage-1 architecture/basis/cutoffs/warps. Only a
    //   target refit with --zbl 2 may change the baseline from mode 1 to 2.
    // - Maps elements strictly by atomic number Z.
    // - Maps heads strictly by exact head name (never silently clones head 0 for a new head!).
    // - Explicit parent overrides via init_head_map[dst_head_name] = src_head_name (rejects missing parent).
    // - Transfers compatible Stage-2, collective response (chi/W_coll/G_coll), and 2-body pair tail (W_tail)!
    bool init_trunk_from_ckpt(
        const std::string& path,
        const std::map<std::string, std::string>& init_head_map = {},
        bool use_ema = true,
        std::string* err_out = nullptr,
        bool* inherited_bank = nullptr,
        bool keep_replay_e0 = false)
    {
        auto fail = [&](const std::string& m) -> bool { if (err_out) *err_out = m; return false; };
        CkptData ck;
        if (!read_ckpt_file(path, ck, err_out)) return false;
        if (ck.cfg.mirap() || cfg.mirap() || ck.cfg.facto_s || cfg.facto_s || ck.cfg.f4 || cfg.f4)
            return fail("init_trunk: standalone model has no Loup trunk");
        const LoupFConfig& sc = ck.cfg;
        if (inherited_bank) *inherited_bank = sc.overlap_bank != 0;

        auto close_d = [](double a, double b) { return std::fabs(a - b) <= 1e-9; };
        const bool refit_core = sc.zbl_on == 1 && cfg.zbl_on == 2;
        if (sc.packet_gates && !cfg.packet_gates)
            return fail("init_trunk: cannot collapse packet gates");
        if (sc.spline_knots != cfg.spline_knots || sc.spline_degree != cfg.spline_degree)
            return fail("init_trunk: cannot change Stage-1 spline basis");
        if (sc.rotate_channels && !cfg.rotate_channels)
            return fail("init_trunk: cannot discard channel rotations");
        if (sc.site_rank>cfg.site_rank)
            return fail("init_trunk: cannot discard elemental site factors");
        if (sc.shell_phase != cfg.shell_phase)
            return fail("init_trunk: cannot change Stage-1 shell phase");
        if (sc.ace_backbone || cfg.ace_backbone)
            return fail("init_trunk: ACE requires a full checkpoint, not a partial trunk transfer");
        if (sc.angular_transport && !cfg.angular_transport)
            return fail("init_trunk: cannot discard or replace angular transport");
        if (cfg.angular_transport && !sc.angular_transport && std::strcmp(sc.checkpoint_magic(),"LOUPFV35"))
            return fail("init_trunk: angular transport requires a V35 or V43 trunk");
        if (sc.site_joint && !cfg.site_joint)
            return fail("init_trunk: cannot discard or replace a site joint");
        if (cfg.site_joint && !sc.site_joint && std::strcmp(sc.checkpoint_magic(),"LOUPFV35"))
            return fail("init_trunk: site joint requires a V35 or V42 trunk");
        if (sc.joint_size() && sc.pair_kernel()!=cfg.pair_kernel())
            return fail("init_trunk: cannot discard or replace a P14 joint");
        if (sc.matrix_depth > cfg.matrix_depth)
            return fail("init_trunk: cannot discard compact matrix products");
        if (sc.tensor_rank > cfg.tensor_rank)
            return fail("init_trunk: cannot discard cross-radial tensor factors");
        if (sc.relay > cfg.relay)
            return fail("init_trunk: cannot drop Relay channels");
        if (sc.tensor_norm != cfg.tensor_norm)
            return fail("init_trunk: cannot change tensor normalization");
        if (sc.invariant_compression != cfg.invariant_compression)
            return fail("init_trunk: cannot change invariant compression");
        if (sc.chemical_mix>=3 && cfg.chemical_mix>=3 && sc.chemical_mix!=cfg.chemical_mix &&
            !(sc.chemical_mix==4 && cfg.free_pairs()))
            return fail("init_trunk: cannot change chemical exchange parity");
        if (sc.chemical_mix > cfg.chemical_mix || (sc.chemical_mix==2 && cfg.chemical_mix!=2))
            return fail("init_trunk: cannot drop chemical radial matrices");
        if (sc.ordered > cfg.ordered)
            return fail("init_trunk: cannot drop ordered chemical factors or collapse DFT senders");
        if (sc.refine && !cfg.refine)
            return fail("init_trunk: cannot drop local tensor refinement");
        if (sc.overlap_bank && !cfg.overlap_bank)
            return fail("init_trunk: cannot collapse an overlap bank; use --overlap-bank 1");
        if (sc.private_width && sc.private_width != cfg.private_width)
            return fail("init_trunk: cannot collapse private columns; use --private-width 16");
        if (sc.s1_kind != cfg.s1_kind || sc.s1_regime != cfg.s1_regime ||
            sc.D_in1 != cfg.D_in1 || sc.k2 != cfg.k2 || sc.H1 != cfg.H1 || sc.H_exp != cfg.H_exp ||
            sc.basis_r2 != cfg.basis_r2 || sc.cutoff_order != cfg.cutoff_order ||
            (sc.zbl_on != cfg.zbl_on && !refit_core) ||
            !close_d(sc.rc1, cfg.rc1) || !close_d(sc.warp1, cfg.warp1))
        {
            return fail("init_trunk: incompatible Stage-1 config/basis/rc1/warp1/zbl in " + path);
        }
        if (refit_core)
            std::printf("[Transfer] ZBL 1 -> 2: changing core for target refit; total PES is not preserved\n");
        // Check matched elements have compatible lmax(Z)
        int z2s[MAX_Z + 1];
        for (int z = 0; z <= MAX_Z; ++z) z2s[z] = -1;
        for (int s = 0; s < sc.S; ++s) if (sc.sp_z[s] >= 1 && sc.sp_z[s] <= MAX_Z) z2s[sc.sp_z[s]] = s;
        for (int sd = 0; sd < cfg.S; ++sd) {
            int ss = z2s[cfg.sp_z[sd]];
            if (ss >= 0 && sc.sp_lmax[ss] != cfg.sp_lmax[sd])
                return fail("init_trunk: lmax mismatch for Z=" + std::to_string(cfg.sp_z[sd]));
        }

        // Validate explicit --init-head parent names exist in source checkpoint and target vocab
        std::map<std::string, int> src_head_idx;
        for (int h = 0; h < ck.vocab.n_heads; ++h) src_head_idx[ck.vocab.head_names[h]] = h;
        for (const auto& kv : init_head_map) {
            if (src_head_idx.find(kv.second) == src_head_idx.end())
                return fail("init_trunk: --init-head parent '" + kv.second + "' not found in " + path);
        }

        if (keep_replay_e0) {
            if (refit_core || ck.vocab.e0.size()!=size_t(sc.S)*sc.n_heads)
                return fail("init_trunk: --keep-replay-e0 requires unchanged core and source references");
            for (int sd=0;sd<cfg.S;++sd)
                if (z2s[cfg.sp_z[sd]] < 0)
                    return fail("init_trunk: --keep-replay-e0 requires all target species in source");
            if (std::none_of(vocab.head_names.begin(), vocab.head_names.end(), [&](const std::string& name){
                    return src_head_idx.count(name) && !init_head_map.count(name); }))
                return fail("init_trunk: --keep-replay-e0 requires a same-name, non-cloned head");
        }

        // Check Stage-2 compatibility if both enable Stage-2
        bool xfer_s2 = (cfg.p_dim > 0 && sc.p_dim > 0);
        if (xfer_s2) {
            // A plain P14 trunk lifts exactly into the tensor model with
            // zero residual gains. Never reinterpret the V9 readout weights.
            const bool lift = (!sc.message_pass && cfg.tensor_transport()) ||
                              (sc.message_pass==9 && cfg.split_transport());
            if (sc.p_dim != cfg.p_dim || sc.sw_mode != cfg.sw_mode || sc.pair_context != cfg.pair_context ||
                (!lift && sc.message_pass != cfg.message_pass) ||
                !close_d(sc.rc2, cfg.rc2) || !close_d(sc.warp2, cfg.warp2))
                return fail("init_trunk: incompatible Stage-2 p_dim/sw_mode/pair_context/message_pass/rc2/warp2 in " + path);
        }
        bool xfer_coll = (xfer_s2 && cfg.coll_on && sc.coll_on);
        bool xfer_tail = (cfg.tail_k > 0 && sc.tail_k > 0);
        if (xfer_tail && (sc.tail_k != cfg.tail_k || !close_d(sc.rc_tail, cfg.rc_tail)))
            return fail("init_trunk: incompatible pair tail_k/rc_tail in " + path);

        const std::vector<double>& src = use_ema ? ck.dE : ck.dP;
        std::vector<Real> dst(cfg.off.total);
        LFG1_CUDA_CHECK(cudaMemcpy(dst.data(), d_P, (size_t)cfg.off.total * sizeof(Real), cudaMemcpyDeviceToHost));

        // Preserve exact Stage-1 standardization stats & output scale
        std::memcpy(cfg.mu1, sc.mu1, sizeof(cfg.mu1));
        std::memcpy(cfg.istd1, sc.istd1, sizeof(cfg.istd1));
        cfg.scale = sc.scale;

        auto cpy_blk = [&](int doff, int soff, int cnt) {
            for (int k = 0; k < cnt; ++k) dst[doff + k] = Real(src[soff + k]);
        };

        // Shared Stage-1 weights
        // A shared parent expands exactly into all target private blocks. For
        // private parents remap by Z below, never by order in the target cell.
        const int shared = cfg.H1 - cfg.private_width;
        for (int k=0;k<cfg.D_in1;++k)
            cpy_blk(cfg.off.W1+k*shared, sc.off.W1+k*(sc.H1-sc.private_width), shared);
        if (cfg.overlap_bank) {
            const int n = cfg.D_in1*64;
            cpy_blk(cfg.off.W1+n, sc.off.W1+(sc.overlap_bank ? n : 0), n);
            for (int sd=0;sd<cfg.S;++sd) {
                const int ss = z2s[cfg.sp_z[sd]];
                cfg.route[sd] = ss >= 0 ? sc.route[ss] : 0;
            }
        }
        if (cfg.private_width) {
            for (int sd=0;sd<cfg.S;++sd) {
                int ss = z2s[cfg.sp_z[sd]];
                if (ss<0 && sc.private_width) continue; // new element: common initialization
                for (int k=0;k<cfg.D_in1;++k)
                    cpy_blk(cfg.off.W1+cfg.w1_index(sd,k,shared),
                            sc.off.W1+sc.w1_index(ss,k,shared), cfg.private_width);
            }
        }
        if (cfg.s1_regime > 0) {
            cpy_blk(cfg.off.W_basis1, sc.off.W_basis1, G1_N_BASIS1 * cfg.radial_width());
            cpy_blk(cfg.off.M_mix1,   sc.off.M_mix1,   cfg.RTOT * G1_N_BASIS1);
        }

        // Per-species Stage-1 & expert weights (strictly by Z)
        int matched_sp = 0, matched_heads = 0;
        for (int sd = 0; sd < cfg.S; ++sd) {
            int ss = z2s[cfg.sp_z[sd]];
            if (ss < 0) continue;
            ++matched_sp;
            cpy_blk(cfg.off.ez + sd*cfg.CG, sc.off.ez + ss*sc.CG, cfg.CG);
            if (cfg.site_rank) {
                if (sc.site_rank==cfg.site_rank) {
                    cpy_blk(cfg.site_A(sd),sc.site_A(ss),cfg.D_in1*cfg.site_rank);
                    if (!cfg.direct_site()) cpy_blk(cfg.site_B(sd),sc.site_B(ss),cfg.H1*cfg.site_rank);
                } else if (cfg.direct_site()) {
                    // Fold the source correction only. The shared matrix is
                    // already transferred, and must not be added twice.
                    for (int k=0;k<cfg.D_in1;++k)
                        for (int h=0;h<cfg.H1;++h) {
                            double d=0;
                            for (int j=0;j<sc.site_rank;++j)
                                d+=src[sc.site_A(ss)+k*sc.site_rank+j]*src[sc.site_B(ss)+h*sc.site_rank+j];
                            dst[cfg.site_A(sd)+k*cfg.H1+h]=Real(d);
                        }
                } else {
                    // New A columns keep their initialization. Zero only the
                    // new output paths so their first B gradient is live.
                    std::fill_n(dst.begin()+cfg.site_B(sd),cfg.H1*cfg.site_rank,Real(0));
                    if (sc.site_rank) {
                        for (int k=0;k<cfg.D_in1;++k)
                            cpy_blk(cfg.site_A(sd)+k*cfg.site_rank,sc.site_A(ss)+k*sc.site_rank,sc.site_rank);
                        for (int h=0;h<cfg.H1;++h)
                            cpy_blk(cfg.site_B(sd)+h*cfg.site_rank,sc.site_B(ss)+h*sc.site_rank,sc.site_rank);
                    }
                }
            }
            if (cfg.matrix_depth) {
                const int start=cfg.matrix_offset(sd);
                if (sc.matrix_depth) cpy_blk(start,sc.matrix_offset(ss),sc.matrix_depth*cfg.matrix_layer);
                // Lift a shallower trunk with identity shears. Leave the input
                // projections live so each new output map gets gradients.
                for (int k=sc.matrix_depth*cfg.matrix_rank;k<cfg.matrix_depth*cfg.matrix_rank;++k)
                    std::fill_n(dst.begin()+start+k*18+9,9,Real(0));
            }
            if (cfg.rotate_channels) {
                if (sc.rotate_channels) cpy_blk(cfg.rotor_offset(sd),sc.rotor_offset(ss),cfg.rotor_size);
                else std::fill_n(dst.begin()+cfg.rotor_offset(sd),cfg.rotor_size,Real(0));
            }
            if (cfg.tensor_rank) {
                if (sc.tensor_rank) cpy_blk(cfg.pooled_offset(sd),sc.pooled_offset(ss),sc.pooled_stride());
                // Zero only the new output maps: keep learned or fresh inputs
                // live so a lifted factor has a nonzero first derivative.
                for (int k=sc.tensor_rank;k<cfg.tensor_rank;++k)
                    std::fill_n(dst.begin()+cfg.pooled_offset(sd)+16*k+12,4,Real(0));
            }
            if(cfg.angular_transport) {
                if(sc.angular_transport)cpy_blk(cfg.angular_offset(sd),sc.angular_offset(ss),40);
                else for(int r=0;r<angular::K;++r)
                    std::fill_n(dst.data()+cfg.angular_offset(sd)+angular::width*r+16,4,Real(0));
            }
            if (cfg.relay) {
                std::fill_n(dst.begin()+cfg.relay_offset(sd),cfg.relay_stride(),Real(0));
                if (sc.relay) cpy_blk(cfg.relay_offset(sd),sc.relay_offset(ss),sc.relay_stride());
            }
            if (cfg.chemical_mix) {
                for (int l=0;l<cfg.mix_terms();++l) {
                    if (sc.chemical_mix && l<sc.mix_terms())
                        cpy_blk(cfg.mix_offset(sd,l),sc.mix_offset(ss,l),2*cfg.mix_size());
                    // Missing role terms already start at zero. In product
                    // terms leave A live; zeroing both would kill the gradient.
                    else if (!cfg.role_term(l))
                        std::fill_n(dst.begin()+cfg.mix_offset(sd,l)+cfg.mix_size(),cfg.mix_size(),Real(0));
                }
            }
            if (cfg.ordered) {
                if (sc.ordered) cpy_blk(cfg.order_offset(sd),sc.order_offset(ss),cfg.RTOT);
                // V12 -> V12 inherits senders only through named head transfer below.
                for (int h=0;h<cfg.senders();++h) {
                    if (sc.ordered==1) cpy_blk(cfg.sender_offset(sd,h),sc.sender_offset(ss,0),cfg.RTOT);
                    else if (!sc.ordered) std::fill_n(dst.begin()+cfg.sender_offset(sd,h),cfg.RTOT,Real(0));
                }
            }
            if (cfg.refine) {
                if (sc.refine) cpy_blk(cfg.refine_offset(sd),sc.refine_offset(ss),8);
                else std::fill_n(dst.begin()+cfg.refine_offset(sd),8,Real(0));
            }
            cpy_blk(cfg.off.Pv1 + sd*(cfg.R1*cfg.CG)*cfg.K1, sc.off.Pv1 + ss*(sc.R1*sc.CG)*sc.K1, (cfg.R1*cfg.CG)*cfg.K1);
            cpy_blk(cfg.off.Pq1 + sd*(cfg.R2*cfg.CG)*cfg.K2, sc.off.Pq1 + ss*(sc.R2*sc.CG)*sc.K2, (cfg.R2*cfg.CG)*cfg.K2);
            cpy_blk(cfg.off.Po1 + sd*(cfg.R3*cfg.CG)*cfg.K3, sc.off.Po1 + ss*(sc.R3*sc.CG)*sc.K3, (cfg.R3*cfg.CG)*cfg.K3);
            cpy_blk(cfg.off.Ph1 + sd*(cfg.R4*cfg.CG)*cfg.K4, sc.off.Ph1 + ss*(sc.R4*sc.CG)*sc.K4, (cfg.R4*cfg.CG)*cfg.K4);
            cpy_blk(cfg.off.b1 + sd*cfg.H1, sc.off.b1 + ss*sc.H1, cfg.H1);
            cpy_blk(cfg.off.W_exp + sd*cfg.H1*cfg.H_exp, sc.off.W_exp + ss*sc.H1*sc.H_exp, cfg.H1*cfg.H_exp);
            cpy_blk(cfg.off.b_exp + sd*cfg.H_exp, sc.off.b_exp + ss*sc.H_exp, cfg.H_exp);
            cpy_blk(cfg.off.u_exp + sd*cfg.H_exp, sc.off.u_exp + ss*sc.H_exp, cfg.H_exp);
            if (cfg.s1_regime == 2)
                cpy_blk(cfg.off.psi1 + sd*G1_RANK_FACT*G1_N_BASIS1, sc.off.psi1 + ss*G1_RANK_FACT*G1_N_BASIS1, G1_RANK_FACT*G1_N_BASIS1);
        }

        // Strict named head transfer (exact head name match OR explicit --init-head dst=src; never silent head-0 clone!)
        for (int hd = 0; hd < cfg.n_heads; ++hd) {
            const std::string& dname = vocab.head_names[hd];
            int hs = -1;
            auto it_ov = init_head_map.find(dname);
            if (it_ov != init_head_map.end()) {
                hs = src_head_idx[it_ov->second];
            } else {
                auto it_exact = src_head_idx.find(dname);
                if (it_exact != src_head_idx.end()) hs = it_exact->second;
            }
            if (hs < 0) continue;
            ++matched_heads;
            for (int sd = 0; sd < cfg.S; ++sd) {
                int ss = z2s[cfg.sp_z[sd]];
                if (ss < 0) continue;
                // A new method may borrow network weights, never its parent's energy gauge.
                if (keep_replay_e0 && it_ov==init_head_map.end())
                    vocab.e0[hd*cfg.S + sd]=ck.vocab.e0[hs*sc.S + ss];
                cpy_blk(cfg.off.u_head + (hd*cfg.S + sd)*cfg.H1, sc.off.u_head + (hs*sc.S + ss)*sc.H1, cfg.H1);
                if (sc.ordered==2) cpy_blk(cfg.sender_offset(sd,hd),sc.sender_offset(ss,hs),cfg.RTOT);
            }
        }

        // Per-pair Stage-1 weights
        for (int a = 0; a < cfg.S; ++a) {
            int sa = z2s[cfg.sp_z[a]]; if (sa < 0) continue;
            for (int b = sc.free_pairs() ? 0 : a; b < cfg.S; ++b) {
                int sb = z2s[cfg.sp_z[b]]; if (sb < 0) continue;
                if (sc.free_pairs())
                    cpy_blk(cfg.pair_offset(a,b),sc.pair_offset(sa,sb),cfg.RTOT*G1_NB);
                if (b<a) continue;
                int pd = g1_sym_pair(a, b, cfg.S), ps = g1_sym_pair(sa, sb, sc.S);
                if (cfg.s1_regime == 0) cpy_blk(cfg.off.W_rad1 + pd*cfg.RTOT*G1_NB, sc.off.W_rad1 + ps*sc.RTOT*G1_NB, cfg.RTOT*G1_NB);
                else if (cfg.s1_regime == 1) cpy_blk(cfg.off.G_pair1 + pd*G1_N_BASIS1, sc.off.G_pair1 + ps*G1_N_BASIS1, G1_N_BASIS1);
            }
        }

        // Stage-2 transfer
        if (xfer_s2) {
            cpy_blk(cfg.off.theta_tm, sc.off.theta_tm, cfg.n_tm);
            if (sc.joint_size())
                cpy_blk(cfg.joint_offset(),sc.joint_offset(),sc.joint_size());
            else if (cfg.joint_size()) {
                for (int k=0;k<2;++k) std::fill_n(dst.data()+cfg.joint_offset()+k*(cfg.joint_size()/2),2,Real(0));
                std::puts(cfg.scalar_joint ? "[Init-Trunk] P14 scalar joint: zero output, trainable even and odd amplitudes"
                                           : "[Init-Trunk] P14 bond joint: zero output, trainable QQ and scalar-Q");
            }
            if (cfg.s1_regime > 0) cpy_blk(cfg.off.W_basis2, sc.off.W_basis2, cfg.filters2() * G1_NB);
            if (cfg.split_transport())
                cpy_blk(cfg.off.W_basis2+cfg.transport_shift(),sc.off.W_basis2+sc.transport_shift(),4*G1_NB);
            const int s_in = cfg.H1 + cfg.R0 * cfg.CG;
            for (int sd = 0; sd < cfg.S; ++sd) {
                int ss = z2s[cfg.sp_z[sd]]; if (ss < 0) continue;
                if (sc.chemical_mix==2) cpy_blk(cfg.second_offset(sd),sc.second_offset(ss),4*G1_NB);
                const int width=sc.message_stride();
                if (width)
                    cpy_blk(cfg.message_offset()+width*sd,sc.message_offset()+width*ss,width);
                else if (cfg.tensor_transport())
                    std::fill_n(dst.data()+cfg.message_offset()+cfg.message_stride()*sd,cfg.message_stride(),Real(0));
                cpy_blk(cfg.off.W_xs + sd*s_in*cfg.n0, sc.off.W_xs + ss*s_in*sc.n0, s_in*cfg.n0);
                cpy_blk(cfg.off.b_xs + sd*cfg.n0, sc.off.b_xs + ss*sc.n0, cfg.n0);
                cpy_blk(cfg.off.W_xv + sd*2*cfg.K1, sc.off.W_xv + ss*2*sc.K1, 2*cfg.K1);
                auto copy_gates=[&](int to,int from,int blocks) {
                    int n=cfg.H1*blocks;
                    to+=sd*n*cfg.gate_copies();
                    from+=ss*n*sc.gate_copies();
                    if (cfg.packet_gates==sc.packet_gates) cpy_blk(to,from,n*cfg.gate_copies());
                    else for (int j=0;j<n;++j) std::fill_n(dst.data()+to+6*j,6,Real(src[from+j]));
                };
                copy_gates(cfg.off.W_gv,sc.off.W_gv,2);
                if (cfg.has_q) {
                    cpy_blk(cfg.off.W_xq + sd*cfg.K2, sc.off.W_xq + ss*sc.K2, cfg.K2);
                    copy_gates(cfg.off.W_gq,sc.off.W_gq,1);
                }
                if (cfg.sw_mode > 0) {
                    cpy_blk(cfg.off.W_sw + sd*cfg.H1, sc.off.W_sw + ss*sc.H1, cfg.H1);
                    dst[cfg.off.b_sw + sd] = Real(src[sc.off.b_sw + ss]);
                }
                if (cfg.s1_regime == 2) cpy_blk(cfg.off.psi2 + sd*G1_RANK_FACT*4, sc.off.psi2 + ss*G1_RANK_FACT*4, G1_RANK_FACT*4);
            }
            for (int a = 0; a < cfg.S; ++a) {
                int sa = z2s[cfg.sp_z[a]]; if (sa < 0) continue;
                for (int b = a; b < cfg.S; ++b) {
                    int sb = z2s[cfg.sp_z[b]]; if (sb < 0) continue;
                    int pd = g1_sym_pair(a, b, cfg.S), ps = g1_sym_pair(sa, sb, sc.S);
                    if (cfg.s1_regime == 0) cpy_blk(cfg.off.W_rad2 + pd*4*G1_NB, sc.off.W_rad2 + ps*4*G1_NB, 4*G1_NB);
                    else if (cfg.s1_regime == 1) {
                        int n=cfg.filters2();
                        cpy_blk(cfg.off.G_pair2 + pd*n, sc.off.G_pair2 + ps*n, n);
                        if (cfg.split_transport())
                            cpy_blk(cfg.off.G_pair2+cfg.transport_shift()+pd*n,sc.off.G_pair2+sc.transport_shift()+ps*n,n);
                    }
                }
            }
        }

        // Collective response transfer (chi, W_coll, G_coll)
        if (xfer_coll) {
            for (int sd = 0; sd < cfg.S; ++sd) {
                int ss = z2s[cfg.sp_z[sd]]; if (ss < 0) continue;
                dst[cfg.off.chi + sd] = Real(src[sc.off.chi + ss]);
                if (cfg.s1_regime == 2)
                    cpy_blk(cfg.off.G_coll + sd*G1_RANK_FACT, sc.off.G_coll + ss*G1_RANK_FACT, G1_RANK_FACT);
            }
            if (cfg.s1_regime == 0) {
                for (int a = 0; a < cfg.S; ++a) {
                    int sa = z2s[cfg.sp_z[a]]; if (sa < 0) continue;
                    for (int b = a; b < cfg.S; ++b) {
                        int sb = z2s[cfg.sp_z[b]]; if (sb < 0) continue;
                        int pd = g1_sym_pair(a, b, cfg.S), ps = g1_sym_pair(sa, sb, sc.S);
                        cpy_blk(cfg.off.W_coll + pd*G1_NB, sc.off.W_coll + ps*G1_NB, G1_NB);
                    }
                }
            } else {
                cpy_blk(cfg.off.W_coll, sc.off.W_coll, G1_NB);
                if (cfg.s1_regime == 1) {
                    for (int a = 0; a < cfg.S; ++a) {
                        int sa = z2s[cfg.sp_z[a]]; if (sa < 0) continue;
                        for (int b = a; b < cfg.S; ++b) {
                            int sb = z2s[cfg.sp_z[b]]; if (sb < 0) continue;
                            int pd = g1_sym_pair(a, b, cfg.S), ps = g1_sym_pair(sa, sb, sc.S);
                            dst[cfg.off.G_coll + pd] = Real(src[sc.off.G_coll + ps]);
                        }
                    }
                }
            }
        }

        // 2-body pair tail transfer (W_tail)
        if (xfer_tail) {
            for (int a = 0; a < cfg.S; ++a) {
                int sa = z2s[cfg.sp_z[a]]; if (sa < 0) continue;
                for (int b = a; b < cfg.S; ++b) {
                    int sb = z2s[cfg.sp_z[b]]; if (sb < 0) continue;
                    int pd = g1_sym_pair(a, b, cfg.S), ps = g1_sym_pair(sa, sb, sc.S);
                    cpy_blk(cfg.off.W_tail + pd*cfg.tail_k, sc.off.W_tail + ps*sc.tail_k, cfg.tail_k);
                }
            }
        }

        if(cfg.angular_transport) {
            if(sc.angular_transport)cpy_blk(cfg.angular_offset(cfg.S),sc.angular_offset(sc.S),16);
            else std::puts("[Init-Trunk] Angular transport: zero v/Q gains for transferred elements");
        }
        if (cfg.site_joint) {
            if (sc.site_joint) cpy_blk(cfg.site_joint_offset(),sc.site_joint_offset(),SITE_JOINT_PARAMS);
            else {
                cfg.init_site_joint(dst,true);
                std::puts("[Init-Trunk] Site joint: V35 lift with zero feedback amplitudes");
            }
        }
        LFG1_CUDA_CHECK(cudaMemcpy(d_P,   dst.data(), (size_t)cfg.off.total * sizeof(Real), cudaMemcpyHostToDevice));
        LFG1_CUDA_CHECK(cudaMemcpy(d_ema, dst.data(), (size_t)cfg.off.total * sizeof(Real), cudaMemcpyHostToDevice));
        std::printf("[Init-Trunk] Transferred from %s (sp %d/%d, heads %d/%d, s2=%d, coll=%d, tail=%d, scale=%.4f, freeze_s1=%d)\n",
                    path.c_str(), matched_sp, cfg.S, matched_heads, cfg.n_heads,
                    (int)xfer_s2, (int)xfer_coll, (int)xfer_tail, cfg.scale, cfg.freeze_s1);
        return true;
    }

    // ---- Export Trained Stage-2 B2-P14+ Weights to Gate 0A FP16-Cubic LUTs & B2P14Packet ----
    void export_stage2_to_gate0a(
        const Real* P_ptr,
        loup_f::B2PParamsF32& out_Pf32,
        std::vector<uint4>& out_lut_h16, float2& axial,
        float (&joint)[loup_f::B2P_SCALAR_PARAMS]) const
    {
        if (!cfg.pair_energy()) throw std::invalid_argument("Gate0A export requires a reciprocal pair energy");
        std::vector<Real> hP(cfg.off.total);
        LFG1_CUDA_CHECK(cudaMemcpy(hP.data(), P_ptr, (size_t)cfg.off.total * sizeof(Real), cudaMemcpyDeviceToHost));
        axial = cfg.axial_weights(hP.data());
        if (cfg.joint_size()) std::copy_n(hP.data()+cfg.joint_offset(),cfg.joint_size(),joint);
        B2PTm<Real> tm;
        unpack_theta_tm(cfg.p_dim, hP.data() + cfg.off.theta_tm, tm);
        out_Pf32 = loup_f::B2PParamsF32{};
        for (int k = 0; k < 2; ++k) {
            for (int a = 0; a < 5; ++a)
                for (int b = 0; b < 5; ++b) out_Pf32.S[k][a][b] = (float)tm.S[k][a][b];
            for (int a = 0; a < 2; ++a)
                for (int b = 0; b < 2; ++b) out_Pf32.V[k][a][b] = (float)tm.V[k][a][b];
            out_Pf32.Q[k] = (float)tm.Q[k];
            for (int a = 0; a < 5; ++a)
                for (int b = 0; b < 2; ++b) out_Pf32.C[k][a][b] = (float)tm.C[k][a][b];
            out_Pf32.D[k][0] = (float)tm.D[k][0]; out_Pf32.D[k][1] = (float)tm.D[k][1];
        }

        // Build exact cubic Hermite LUT over rho in [0, rc2^2] with LUT_NI = 64 bins
        const int NI = loup_f::LUT_NI;
        const double du = (cfg.rc2 * cfg.rc2) / double(NI);
        out_lut_h16.resize((size_t)cfg.n_pairs * NI * 2);

        auto eval_host_s2 = [&](int spi, int spj, double rho, double fv[4], double df_drho[4]) {
            double phi[G1_NB], dphi[G1_NB];
            double r2_clamped = std::max(rho, 1e-12);
            eval_cheb_basis<double>(r2_clamped, 1.0 / cfg.rc2, 1.0 / (cfg.rc2 * cfg.rc2),
                                    cfg.basis_r2, cfg.warp2, phi, dphi, cfg.cutoff_order);
            int pid = g1_sym_pair(spi, spj, cfg.S);
            for (int c = 0; c < 4; ++c) {
                double sv = 0.0, sdv = 0.0;
                if (cfg.s1_regime == 0) {
                    const Real* W = hP.data() + cfg.off.W_rad2 + (size_t)pid * 4 * G1_NB + c * G1_NB;
                    for (int k = 0; k < G1_NB; ++k) { sv += (double)W[k]*phi[k]; sdv += (double)W[k]*dphi[k]; }
                } else {
                    double g = 1.0;
                    if (cfg.s1_regime == 1) g = (double)hP[cfg.off.G_pair2 + pid * 4 + c];
                    else {
                        const Real* pi = hP.data() + cfg.off.psi2 + spi * G1_RANK_FACT * 4;
                        const Real* pj = hP.data() + cfg.off.psi2 + spj * G1_RANK_FACT * 4;
                        g = (double)pi[c]*(double)pj[c] + (double)pi[4+c]*(double)pj[4+c];
                    }
                    for (int k = 0; k < G1_NB; ++k) {
                        double w=cfg.second_basis(hP.data(),spi,spj,c*G1_NB+k);
                        sv+=w*phi[k]; sdv+=w*dphi[k];
                    }
                    sv *= g; sdv *= g;
                }
                fv[c] = sv; df_drho[c] = sdv;
            }
        };

        for (int a = 0; a < cfg.S; ++a) {
            for (int b = a; b < cfg.S; ++b) {
                int pid = g1_sym_pair(a, b, cfg.S);
                for (int lk = 0; lk < NI; ++lk) {
                    double r0 = lk * du, r1 = (lk + 1) * du;
                    double y0[4], dy0[4], y1[4], dy1[4];
                    eval_host_s2(a, b, r0, y0, dy0);
                    eval_host_s2(a, b, r1, y1, dy1);
                    loup_f::CubicBinF64 cb[4];
                    for (int c = 0; c < 4; ++c) {
                        double d0 = dy0[c] * du, d1 = dy1[c] * du;
                        cb[c].c0 = y0[c];
                        cb[c].c1 = d0;
                        cb[c].c2 = 3.0 * (y1[c] - y0[c]) - 2.0 * d0 - d1;
                        cb[c].c3 = 2.0 * (y0[c] - y1[c]) + d0 + d1;
                    }
                    out_lut_h16[((size_t)pid * NI + lk) * 2 + 0] = loup_f::pack_cubic_pair_h2(cb[0], cb[1]);
                    out_lut_h16[((size_t)pid * NI + lk) * 2 + 1] = loup_f::pack_cubic_pair_h2(cb[2], cb[3]);
                }
            }
        }
    }
};

} // namespace loup_f_g1
