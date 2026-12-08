#include "loupt_ws.cuh"
using namespace loupt::ws;

// Keep the archived production dispatch for every shape outside this pilot.
static bool supported(const WsLaunchCtx& x) {
    return x.b2r && x.use_two_l_l1 && x.ok_l2_c4 && x.C == 16 && x.H == 32 &&
           x.Sp == 2 && x.C0 == 0 && x.W.nb == 8 && x.dg_mode == 2 &&
           !x.W.basis_r2 && x.W.l1_eqgate;
}

extern "C" void real_fwd(const WsLaunchCtx&) asm("__real__ZN5loupt2ws19ws_launch_l1_fwd_r1ERKNS0_11WsLaunchCtxE");
extern "C" void wrap_fwd(const WsLaunchCtx&) asm("__wrap__ZN5loupt2ws19ws_launch_l1_fwd_r1ERKNS0_11WsLaunchCtxE");
extern "C" void real_dg(const WsLaunchCtx&) asm("__real__ZN5loupt2ws15ws_launch_l1_dgERKNS0_11WsLaunchCtxE");
extern "C" void wrap_dg(const WsLaunchCtx&) asm("__wrap__ZN5loupt2ws15ws_launch_l1_dgERKNS0_11WsLaunchCtxE");

extern "C" void wrap_fwd(const WsLaunchCtx& x) {
    if (!supported(x)) { real_fwd(x); return; }
    auto fn = replay_k_ws_l1_fwd_tc_l2<16,8,8,32,2,0,false,0,0,2,false,true,8>;
    if (x.first_run) {
        fprintf(stderr, "WAVE_INPUT_FP16 forward NB8 DG2\n");
        if (x.carve_smem) {
            cudaFuncSetAttribute((const void*)fn,cudaFuncAttributePreferredSharedMemoryCarveout,cudaSharedmemCarveoutMaxShared);
            cudaGetLastError();
        }
    }
    fn<<<x.b64,64,0,x.st>>>(x.Np,x.blkz,x.perm,x.wo1,x.v1,x.s0,x.sp0,x.sws,x.ezs,x.e0z,x.W,
        x.Eml,x.fuse_eg ? x.Eg : nullptr,nullptr,x.Hh,x.send_q,x.send_vz,x.Vr,
        x.Sd_tc,x.PQ1_tc,x.PQ2_tc,x.xm,x.vs,x.b2p16,x.dGsp_f,x.dGsp_16,x.dGc0_f,x.dGc0_16);
}
extern "C" void wrap_dg(const WsLaunchCtx& x) {
    if (!supported(x)) { real_dg(x); return; }
    if (x.first_run) fprintf(stderr, "WAVE_INPUT_FP16 reverse NB8 DG2\n");
    k_ws_eqgate_bwd<32,true><<<x.b128,128,0,x.st>>>(x.Np,x.blkz,x.perm,x.Hh,x.dsend_q,x.dsend_vz,x.dVr,x.W,x.dHh);
    replay_k_ws_l1_dG_tc_l2<16,8,8,32,2,0,0,0,2,true,8><<<x.b64,128,0,x.st>>>(
        x.Np,x.blkz,x.perm,x.Sd_tc,x.PQ1_tc,x.PQ2_tc,x.dHh,x.dsend_q,x.dsend_vz,x.dVr,
        x.sws,x.dXm,x.dVs,x.W,x.dGsp_f,x.dGsp_16,x.dGc0_f,x.dGc0_16);
}
