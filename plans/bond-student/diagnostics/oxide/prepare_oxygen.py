"""Extend the frozen STO checkpoint's O–O screened-nuclear radius."""

import argparse
from pathlib import Path
import re


def write_checkpoint(source, target):
    checkpoint = source.read_text(encoding="utf-8")
    radii = re.search(r"^rs (.+)$", checkpoint, re.MULTILINE).group(1).split()
    if len(radii) != 9 or abs(float(radii[0]) - 0.858) > 1e-8:
        raise ValueError(f"{source} has different pair radii")
    if "species 8 22 38\n" not in checkpoint:
        raise ValueError(f"{source} has a different species order")
    radii[0] = "2.12"
    checkpoint, count = re.subn(r"^rs .+$", "rs " + " ".join(radii), checkpoint, flags=re.MULTILINE)
    if count != 1:
        raise ValueError("Expected one pair-radius table")
    checkpoint, count = re.subn(r"^opt rs_pair s:$", "opt rs_pair s:8-8=2.12", checkpoint, flags=re.MULTILINE)
    if count != 1:
        raise ValueError("Expected the original empty rs_pair override")
    target.write_text(checkpoint, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    write_checkpoint(args.source, args.target)
