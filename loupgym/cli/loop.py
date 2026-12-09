"""``loupgym loop``: tools of the active-learning loop (``docs/loupgym/active.md``).

- ``loupgym loop bench``: the replay benchmark on the synthetic twin (S0-S3 and ablations, DSF over seeds);
- ``loupgym loop label``: label frames with a LoupDFT protocol into a label store (worker process);
- ``loupgym loop status``: the counts of a label store.
"""
from __future__ import annotations

import json
import shlex
import sys
from pathlib import Path


def add_parser(sub):
    parser = sub.add_parser(
        "loop",
        help="active learning: replay benchmark, DFT labelling into a label store",
        description="Tools of the closed active-learning loop for distilled students (docs/loupgym/active.md).",
    )
    lsub = parser.add_subparsers(dest="loop_command", metavar="ACTION")

    b = lsub.add_parser("bench", help="replay benchmark on the synthetic twin",
                        description="Runs the arms (S0 DFT-only, S1 random, S2 coverage, S3 loop, S3 ablations) on "
                                    "the synthetic twin over seeds and writes bench.json, runs.json and bench.md.")
    b.add_argument("--seeds", default="0,1,2,3,4,5", help="comma list of seeds (default 0-5)")
    b.add_argument("--arms", default="S0,S1,S2,S3", help="comma list of arms, or 'all' (default S0,S1,S2,S3)")
    b.add_argument("--batch", type=int, default=16, help="DFT frames per round (default 16)")
    b.add_argument("--cap", type=int, default=192, help="labels per campaign (default 192)")
    b.add_argument("--preset", default="accurate", choices=("fast50", "balanced", "accurate"),
                   help="the twin student's capacity (default accurate)")
    b.add_argument("--taus", default="5,2,1", help="targets for B*(tau), meV/A (default 5,2,1)")
    b.add_argument("--stop-target", type=float, default=None, metavar="MEV_A",
                   help="also run S3 with the controller to this target and check where it stops")
    b.add_argument("--stop-cap", type=int, default=600, help="label cap of the stop-rule run (default 600)")
    b.add_argument("--world", action="append", default=[], metavar="KEY=VALUE",
                   help="a WorldConfig field (repeatable), e.g. prod_traj=16")
    b.add_argument("-o", "--output", default="./loop_bench", metavar="DIR", help="output folder")
    b.add_argument("--quiet", action="store_true", help="suppress progress output")
    b.set_defaults(run=_bench)

    lab = lsub.add_parser("label", help="label frames with a LoupDFT protocol into a label store",
                          description="Writes one job of the frames not yet in the store under the protocol, runs "
                                      "the LoupDFT worker on it and adds a record per frame (ok, failed or "
                                      "rejected) to the store.")
    lab.add_argument("--frames", required=True, action="append", metavar="FILE",
                     help="frames to label (.extxyz/.xyz/.traj, repeatable)")
    lab.add_argument("--protocol", required=True, metavar="JSON", help="the labelling protocol (Protocol fields)")
    lab.add_argument("--store", required=True, metavar="DIR", help="the label store folder")
    lab.add_argument("--workdir", default=None, metavar="DIR", help="job folders (default STORE/jobs)")
    lab.add_argument("--python", default=None, help="LoupDFT's python (default ~/environments/loupdft/bin/python)")
    lab.add_argument("--loupdft-root", default=None, metavar="DIR", help="LoupDFT checkout (default $LOUPDFT_ROOT)")
    lab.add_argument("--prefix", default="", help="command prefix of the worker, e.g. a GPU reservation (shell words)")
    lab.add_argument("--stratum", default="production", help="stratum of frames without one (default production)")
    lab.add_argument("--write-only", action="store_true",
                     help="write the job folder and stop (run the worker elsewhere, then --read-job)")
    lab.add_argument("--read-job", default=None, metavar="DIR", help="read a finished job folder into the store")
    lab.set_defaults(run=_label)

    st = lsub.add_parser("status", help="counts of a label store")
    st.add_argument("--store", required=True, metavar="DIR")
    st.set_defaults(run=_status)

    def _usage(args):
        parser.print_usage(sys.stderr)
        print("loupgym loop: error: an action is required (bench, label, status)", file=sys.stderr)
        return 2

    parser.set_defaults(run=_usage)


def _bench(args) -> int:
    from ..active.bench import ARMS, BenchConfig, run_bench
    from ..active.twin import WorldConfig
    from loupmd.errors import InputError

    arms = tuple(ARMS) if args.arms == "all" else tuple(a.strip() for a in args.arms.split(",") if a.strip())
    unknown = [a for a in arms if a not in ARMS]
    if unknown:
        raise InputError(f"unknown arms {unknown}; known: {', '.join(ARMS)}")
    fields = set(WorldConfig.__dataclass_fields__)
    world = {}
    for item in args.world:
        k, _, v = item.partition("=")
        if k not in fields or not _:
            raise InputError(f"--world {item!r}: expected KEY=VALUE with KEY one of {sorted(fields)}")
        try:
            value = json.loads(v)
        except json.JSONDecodeError:
            raise InputError(f"--world {item!r}: the value must be a number or a JSON list") from None
        world[k] = tuple(value) if isinstance(value, list) else value
    cfg = BenchConfig(seeds=tuple(int(s) for s in args.seeds.split(",")), arms=arms, batch=args.batch,
                      label_cap=args.cap, preset=args.preset,
                      taus=tuple(float(t) / 1000.0 for t in args.taus.split(",") if t.strip()),
                      stop_target=None if args.stop_target is None else args.stop_target / 1000.0,
                      stop_cap=args.stop_cap, world=world)
    log = (lambda m: None) if args.quiet else (lambda m: print(m, flush=True))
    run_bench(cfg, args.output, log=log)
    if not args.quiet:
        print((Path(args.output) / "bench.md").read_text())
    return 0


def _read_frames(paths, stratum):
    from ase.io import read

    from ..active.frames import tag

    out = []
    for p in paths:
        for t, a in enumerate(read(p, ":")):
            if "frame_id" not in a.info:
                tag(a, trajectory_id=a.info.get("trajectory_id", Path(p).stem),
                    stratum=a.info.get("stratum", stratum), condition=a.info.get("condition", ""),
                    time=int(a.info.get("time", t)))
            out.append(a)
    return out


def _label(args) -> int:
    from ..active.frames import frame_id
    from ..active.labellers.loupdft import DEFAULT_PYTHON, LoupDFTLabeller
    from ..active.protocol import Protocol
    from ..active.store import LabelStore

    protocol = Protocol.from_dict(json.loads(Path(args.protocol).read_text()))
    store = LabelStore(args.store)
    lab = LoupDFTLabeller(protocol, args.workdir or Path(args.store) / "jobs", python=args.python or DEFAULT_PYTHON,
                          loupdft_root=args.loupdft_root, command_prefix=shlex.split(args.prefix),
                          run_job=not args.write_only)
    frames = _read_frames(args.frames, args.stratum)
    todo = [a for a in frames if store.get(frame_id(a), lab.protocol_hash) is None]
    print(f"{len(frames)} frames, {len(frames) - len(todo)} already in the store under protocol "
          f"{lab.protocol_hash[:12]}, {len(todo)} to label")
    if not todo:
        return 0
    if args.read_job:
        records = lab.read_job(todo, Path(args.read_job), {"source": "loupgym loop label"}, missing="skip")
        if lab.missing:
            print(f"{lab.missing} frames have no result in the job: not stored; read it again later or label "
                  f"them anew")
    else:
        records = lab.label(todo, provenance={"source": "loupgym loop label"})
        if args.write_only:
            print(f"job written to {lab.jobs[-1]}; run the worker there, then --read-job {lab.jobs[-1]}")
            return 0
    added = store.extend(records)
    for r in records:
        e = f"{r.energy:.6f} eV" if r.energy is not None else "-"
        print(f"{r.frame_id[:12]} {r.status:8s} {e} {json.dumps(r.details.get('rejected', ''))}")
    print(json.dumps({"added": added, **lab.counts}, default=float))
    return 0


def _status(args) -> int:
    from ..active.store import LabelStore

    print(json.dumps(LabelStore(args.store).summary(), indent=1))
    return 0
