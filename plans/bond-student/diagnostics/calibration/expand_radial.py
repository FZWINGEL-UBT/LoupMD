"""Transfer a fitted water checkpoint into either of the tested wider radial bases."""
import argparse
from pathlib import Path


def expand(source, destination, layer):
    rows = source.read_text().splitlines()
    slots = next(i for i, line in enumerate(rows) if line.startswith("slots "))
    params = next(i for i, line in enumerate(rows) if line.startswith("params "))
    count = int(rows[slots].split()[1])
    old_weights = rows[params + 1:]
    assert len(old_weights) == int(rows[params].split()[1])
    header = rows[:slots + 1]
    if layer == "first":
        names = {"C1_0", "C1_1", "C1_2"}
        old_width, new_width, pair_map = 4, 8, (0, 1, 2, 3)
        old_pairs = 4
        replacements = {"opt nb 4": "opt nb 8", "nb 4": "nb 8"}
    else:
        names = {"Wss", "Wsd", "Wdd1", "Wdd2"}
        old_width, new_width, pair_map = 8, 12, (0, 1, 1, 2)
        old_pairs = 3
        replacements = {"opt nb2 8": "opt nb2 12", "opt b2r_sp 1": "opt b2r_sp 2"}
    for old, new in replacements.items():
        header[header.index(old)] = new
    result = []
    found = set()
    for slot in rows[slots + 1:slots + 1 + count]:
        name, offset, nr, nc = slot.split()
        offset, nr, nc = map(int, (offset, nr, nc))
        values = old_weights[offset:offset + nr * nc]
        if name in names:
            found.add(name)
            assert nr == old_width * old_pairs
            stride = old_width * nc
            padded = []
            for pair in pair_map:
                padded.extend(values[pair * stride:(pair + 1) * stride])
                padded.extend(["0"] * ((new_width - old_width) * nc))
            values = padded
            nr = new_width * len(pair_map)
        header.append(f"{name} {len(result)} {nr} {nc}")
        result.extend(values)
    assert found == names
    header.extend(rows[slots + 1 + count:params])
    with destination.open("x", encoding="utf-8", newline="\n") as out:
        out.write("\n".join(header + [f"params {len(result)}"] + result) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("layer", choices=("first", "second"))
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    expand(args.source, args.destination, args.layer)
