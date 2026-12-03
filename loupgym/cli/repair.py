"""``loupgym repair``: zero the layer-0 radial-bias weights that make a fine-tuned bundle's energy step at r_max."""
from __future__ import annotations


def add_parser(sub):
    parser = sub.add_parser(
        "repair",
        help="fix a fine-tuned .loup whose energy jumps at the cutoff (NVE drift)",
        description=(
            "Bundles from 'loupgym finetune' before 0.0.5 trained layer 0's radial-bias weights, which MACE does "
            "not have. That column is 1 up to r_max, so the energy jumps whenever a pair crosses the cutoff and NVE "
            "runs heat up whatever the timestep. This writes a copy with those weights set to zero (every other "
            "byte unchanged). Without -o it only reports."
        ),
    )
    parser.add_argument("bundle", metavar="BUNDLE", help="the .loup file to check")
    parser.add_argument("-o", "--output", default=None, metavar="FIXED.loup", help="where to write the repaired copy")
    parser.set_defaults(run=run)


def run(args) -> int:
    from ..finetune.repair import cutoff_bias, repair

    if args.output is None:
        r = cutoff_bias(args.bundle)
    else:
        r = repair(args.bundle, args.output)
    state = "energy steps at the cutoff" if r["discontinuous"] else "no step at the cutoff"
    print(f"{args.bundle}: {state} (largest bias weight {r['bias_max']:.3g}, bias column at r_max "
          f"{r['column_at_rmax']:.3g})")
    if args.output is not None:
        print(f"wrote {r['output']} with the bias weights zeroed")
    return 0
