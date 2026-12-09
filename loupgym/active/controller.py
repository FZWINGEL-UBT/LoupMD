"""The controller (plan 5.8): what the audit frames say the next round should be, and when to stop.

| Finding on the audit frames | Next round |
| --- | --- |
| e_SD's upper 95% bound below target in two rounds running, validation passes | stop |
| e_TD at least e_ST | DFT round; the batch doubles from 32 while the gain per label holds |
| e_ST above e_TD | audit share only; teacher labels, harvest, capacity |
| gain per 100 labels below 2% of the error for two rounds | stop; report the floor and which part sets it |
| budget spent | stop; report |

Two rounds running, because a rule that looks every round and stops at the first success is optimistic.

Capacity: in a student-limited round the next speed preset is taken (``escalate``) when e_ST's lower bound is
above the target (a perfect teacher would not be enough) or when e_ST did not fall by 5% since the last
student-limited round. Presets go up only so far (``fast50`` first: the owner's "aim as fast as possible").
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

from .audit import Interval


@dataclass
class ControllerConfig:
    target: float                       # eV/A, force RMSE per component of the student against DFT
    label_cap: int = 600
    rounds_running: int = 2
    min_gain_per_100: float = 0.02      # of the error, per 100 labels
    floor_rounds: int = 2
    batch_start: int = 32
    batch_max: int = 256
    gain_hold: float = 0.5              # the gain per label "holds" while at least this share of the last one
    escalate_gain: float = 0.05


@dataclass
class RoundRecord:
    round: int
    kind: str                           # "dft" or "student" (round 0: "dft")
    batch: int                          # DFT frames asked for this round
    labels: int                         # labelled training frames after this round's labels
    e_SD: Interval
    e_TD: Interval
    e_ST: Interval
    validation_ok: bool = True
    preset: str = "fast50"
    extra: dict = field(default_factory=dict)

    def to_dict(self):
        d = asdict(self)
        return d


@dataclass
class Decision:
    action: str                         # "stop", "dft" or "student"
    reason: str
    batch: int = 0
    escalate: bool = False
    limit: str = ""                     # at a stop: "target", "budget", "floor (teacher)", "floor (student)"


def _gain_per_label(prev: RoundRecord, cur: RoundRecord) -> float | None:
    """Fall of e_SD per label between two rounds' audits (labels counted when the earlier audit was taken)."""
    dl = cur.labels - prev.labels
    if dl <= 0:
        return None
    return (prev.e_SD.point - cur.e_SD.point) / dl


def decide(history: list[RoundRecord], cfg: ControllerConfig) -> Decision:
    last = history[-1]
    run = history[-cfg.rounds_running:]
    if (len(run) == cfg.rounds_running and all(r.e_SD.hi < cfg.target and r.validation_ok for r in run)):
        return Decision("stop", f"e_SD upper 95% bound below {cfg.target * 1000:.1f} meV/A in "
                                f"{cfg.rounds_running} rounds running", limit="target")
    if last.labels >= cfg.label_cap:
        return Decision("stop", f"label budget of {cfg.label_cap} spent", limit="budget")
    # floor: gain per 100 labels below min_gain_per_100 of the error for floor_rounds rounds
    if len(history) > cfg.floor_rounds:
        flat = 0
        for prev, cur in zip(history[-cfg.floor_rounds - 1:-1], history[-cfg.floor_rounds:]):
            g = _gain_per_label(prev, cur)
            if g is not None and g * 100.0 < cfg.min_gain_per_100 * prev.e_SD.point:
                flat += 1
        if flat == cfg.floor_rounds:
            part = "teacher" if last.e_TD.point >= last.e_ST.point else "student"
            return Decision("stop", f"gain per 100 labels below {cfg.min_gain_per_100:.0%} of the error for "
                                    f"{cfg.floor_rounds} rounds; the {part} sets the floor", limit=f"floor ({part})")
    remaining = cfg.label_cap - last.labels
    if last.e_TD.point >= last.e_ST.point:
        dft_rounds = [r for r in history if r.kind == "dft" and r.round > 0]
        batch = cfg.batch_start
        if dft_rounds:
            batch = dft_rounds[-1].batch
            gains = [g for g in (_gain_per_label(p, c) for p, c in zip(history[:-1], history[1:])) if g is not None]
            if len(gains) >= 2 and gains[-1] > 0 and gains[-1] >= cfg.gain_hold * gains[-2]:
                batch = min(cfg.batch_max, 2 * batch)
            elif len(gains) == 1 and gains[-1] > 0:
                batch = min(cfg.batch_max, 2 * batch)
        return Decision("dft", "e_TD >= e_ST: the teacher's part is the larger", batch=max(1, min(batch, remaining)))
    escalate = last.e_ST.lo > cfg.target
    prev_student = [r for r in history[:-1] if r.kind == "student"]
    if prev_student and last.kind == "student":
        p = prev_student[-1]
        if last.e_ST.point > (1.0 - cfg.escalate_gain) * p.e_ST.point:
            escalate = True
    return Decision("student", "e_ST > e_TD: the student's part is the larger", batch=0, escalate=escalate)
