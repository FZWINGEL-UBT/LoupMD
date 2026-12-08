You are the implementing session for the Loup-T fast students in D:\Margraf\LoupMD-fasttiers. A sorting session read
five outside idea documents and one paper and ranked what is worth trying in `plans/loup-t-ideas-to-try.md`
(uncommitted; commit it with your first commit). Read that file first, all of it: section 0 is the state and the
budget, section 1 the ranked queue with pass / kill criteria, sections 2-3 the reasoning per idea, section 4 ready
screens with flags, section 6 what was already ruled out (do not re-propose those). Then work through the queue.

Goal (owner, 3 Dec): push the accuracy / speed front of the fast students. Force error ideally < 20 meV/A, must be
< 40 for any model we keep; MD stability (the 300 -> 5,000 K ramp) still required. Speed: < 1 ns/atom-step on the
B200, <= 5 ns on the A100. Budget for < 1 ns on the B200 is about 670 warp instructions per atom in total.

Order of work

1. Screens that need no code (section 4), queued on the workstations through `.tmp_o/ws_hub` (bases in `jobs_kx.txt`
   and `orig_kv.txt`; flags appended, later flags win), highest rank first:
   - S-A density bound: `--softnorm 1` without `--q16` on kx10's melt line and on kx7, plus the ramp (6 runs each,
     as round kn) against the softnorm 0 controls. Pass: survives the ramp without melt data at <= +1 meV/A.
   - S-B minimal layer 2 at 12-15 edges (b0-b5). Pass: a diet two-layer at rc 3.3 / 3.2 stays < 20.
   - S-C radial-only outer shell (c0-c5, plus `--rc-ang 3.9 --ron-ang 3.4`). Pass: closes more than half of the
     25.7 -> 17.1 gap between kx7 and kx9.
   - S-D water pair cut-offs, S-E radial rank, S-H which 3.9 A shell; then S-F, S-G, S-I as slots free up.
   Before queuing, check that each flag exists in today's `loupt.cu` and does what the file assumes (the sorting session
   read the sources but ran nothing); fix a screen line rather than skip it.

2. Trainer code, while the screens run (native CUDA C++ trainer, never PyTorch; force-loss gradients FD-checked in
   float64 before any training run):
   - A1 directional layer-0 sender columns (dipole, then quadrupole). Pass: lmax 2 rc 3.6 from 25.7 to < 20.
   - A2's fold-compatible bound, if S-A shows softnorm works but costs the C1 fold.
   - `r0 > rc` (layer 0 on its own list) and `--rc-ang` acting on l >= 2 only, if S-C points that way.

3. Engine work (census first, offline SASS / instruction counts on sm_80 / sm_90 / sm_100a before any GPU time):
   - E4 fused radial sweeps (low risk, -0.12 ns or better).
   - E3 atom stage: phase profile at the 12-15 edge shape; target <= ~200 wi/atom.
   - E2(a) SIMT register edge accumulation (census rows), E2(b) tcgen05 + TMEM only as one B200 microbench.
   - E1 solid-harmonic basis in r^2 as a model change (not the reproduce-today's-functions form, which lost 217-236
     SASS against 167): offline census first, target <= ~45 SASS per edge for the forward geometry.
   - E6 load-time variant autotuning: several timings per candidate (single-shot picks were 20-25% slower in 10 of 62
     H200 series in the MTP-GPU paper); never slower than today's hand-picked default.
   Lower ranks (A5-A9, D1, W) after these, in the file's order.

Rules
- Workstations: owner's VPN and go needed; a GPU counts as free if util < 100% (training / tests) but timing needs a
  GPU of its own. Local 5060 Ti for tests, gates and smoke only, never timing, always through `local_gpu.py run`.
  Modal A100s are allowed for Loup-T timings within the budget guard: bundle jobs, compile off-GPU, no idle GPU time.
- Run every longer command in the background and keep working meanwhile; while waiting on jobs, work on the student
  kernels (B200 with all its features).
- Judge an idea against today's base, re-measured, not against old numbers; check that the B side of an A/B really ran
  its path. Multiple time stepping stays a late try.
- Record every result, pass or fail, in `plans/loup-t-ideas-to-try.md` (a status line under the idea and in the
  section 1 table) and in `plans/loup-t-history-digest.md`; engine results also in the ledger as AGENTS.md says.
  Rejected ideas move to section 6 with the measured reason.
- Ask the owner in chat (not cards) before: new Modal spend beyond the guard, anything that changes the bars, and
  whether an extrapolation grade may stand in for surviving the ramp (A2's MaxVol option).

Report after each screen round: a table of shape, edges, valid F, ramp result and ns/atom-step where timed, and which
ideas pass, fail or need a follow-up.
