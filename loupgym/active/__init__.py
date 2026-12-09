"""Closed-loop active learning for Loup students against DFT (``LOUP_ACTIVE_LEARNING_PLAN.md``).

The loop spends DFT single points where a calibrated model predicts the teacher is wrong, fine-tunes the teacher
on them, distils the student from the new teacher and the DFT frames, and stops when a random audit share shows
the student's error against DFT below the target in two rounds running (``docs/loupgym/active.md``).

Modules (numpy and ASE only at import; the GPU back ends import torch and the engine when they are used):

- ``frames``: frame identity (a hash of the geometry), tags, predictions, per-atom force errors.
- ``protocol``: the DFT protocol of a campaign and its hash; acceptance checks of a label.
- ``store``: the append-only label store, keyed by frame hash and protocol, with provenance.
- ``labellers``: ``Labeller.label(frames) -> records``; back ends ``replay``, ``analytic`` (tests) and
  ``loupdft`` (a worker process in LoupDFT's own environment).
- ``novelty``: per-atom leverage and cluster distance against the labelled set (wraps
  ``loupgym.distill.trigger_scores``).
- ``errmodel``: the teacher's per-atom force error predicted from committee spread and leverage (plan 5.4).
- ``select``: routing, the targeted, coverage and audit shares, greedy batches with a posterior discount (5.5).
- ``audit``: errors against DFT with block-bootstrap intervals, split-conformal calibration (5.8).
- ``controller``: the decision table and the two-rounds-running stop (5.8).
- ``teacher`` and ``student``: the updates (fine-tune from the foundation with K fold members; auto-distil).
- ``loop``: one round and a campaign over pluggable back ends.
- ``twin``: the synthetic twin (an analytic "DFT", a perturbed "teacher", a small "student") for CPU tests.
- ``bench``: the replay benchmark (strategies S0 to S3, ablations, the DFT savings factor).
"""
from __future__ import annotations
