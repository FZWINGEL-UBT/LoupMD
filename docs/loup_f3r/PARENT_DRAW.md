# Parent-balanced TRAIN draws for M5

Use this pair to measure what changes when a fixed number of visits to a known
OMat24 parent is spent on more configurations. This is **not** a new split,
new chemistry, an independent-parent test or a model qualification. The G-only
control uses G rows **for the ordinary draws**, not the old G files or the
historical frame-uniform sampler.

## Run the two arms

1. Verify the pinned private **M5** release using [SCALE_DATA.md](SCALE_DATA.md)
   and the [boundary checks](SCALE_BOUNDARY.md). Both arms load the **same**
   5,000,000 TRAIN frames in the same order: MatPES first, then OMat24
   (G ordinary, M3 increment, M5 increment, G protected tail). Do not cut,
   reorder or rewrite the files. Use the same initialization, E0, head
   weights, species, seeds, schedule, batch size and evaluation inputs.
2. Add these arguments to the approved native trainer invocation, substituting
   `base` for **F** and `rotate` for **T**. Set each flag once. Use the same
   `--draw-seed` in both arms, or omit it in both to use `--seed`.

   ```sh
   --epochs 24 --epoch-samples 1048576 \
   --balance-low matpes=65536 --protect-tail omat24=229325 \
   --parent-draw base --parent-anchor 1474560 --parent-period 24
   ```

3. For the exposure comparison start a **single uninterrupted** run per arm
   with `--epochs 72` and otherwise identical draw flags. Do not concatenate
   three 24-epoch runs or resume from E24: draw state starts at visit one each
   invocation. Changing the horizon can also change the learning-rate
   schedule. Exposure matching is not a claim of identical optimization.

`--parent-anchor` counts ordinary OMat24 **rows**, not unique parents or global
indices. `--parent-period` is optional and positive: omit it for continuous
rounds. Omit **all three** parent flags for historical sampling. Parent mode
requires both the MatPES low replay and OMat24 protected tail; the number of
remaining slots must be positive and cannot exceed distinct anchored parents.
No sidecar or evaluation identities are supplied to the sampler. E0, scaling,
frame weights, labels and the full TRAIN population are **not** changed by
these flags. Drawing no added rows does not hide them from full-pool statistics.

## What the two arms actually draw

Every epoch uses all 315,276 MatPES frames once plus 65,536 different replays
from the usual low-force pool (at least half the sites below 0.5 eV/Å in
force norm), all 229,325 protected OMat24 frames once, and **438,439 distinct
ordinary parents**. Uniqueness applies to the ordinary slots, not the fixed
tail: 3,437 anchored parents also occur in that tail. The low replay,
protected ordinals, parent order and site counts at each slot match across
arms. Geometry, directed edges, targets and compute work need not match.
Separate random streams keep sibling counts out of the parent, low and final
mix shuffles. These are paired streams, not a reconstruction of historical
frame-shuffle RNG consumption.

The full nine-digit `agmNNNNNNNNN` from the OMat24 `sid` is the parent.
Anchored ordinary rows must agree on site count and the entire lineage tag
(e.g. `AB3C11_19_spg2`); trailing configuration indices are not parent keys.
Formula/prototype similarity alone never joins parents. The verified M5 index
has **1,624,190** ordinary parents but G ordinary has only **1,474,556**.
The 318,088 added rows from 149,634 parents found in G only in the protected
tail stay in the files but are never eligible for ordinary draws. Their G tail
rows remain mandatory. No exclusions or reservations are relaxed.

| Configurations per anchored parent | F: base parents | T: rotate parents |
|---:|---:|---:|
| 1 | 1,474,555 | 223,844 |
| 2 | 0 | 8,090 |
| 3 | 0 | 1,073,202 |
| 4 | 0 | 169,419 |
| 5 | 1 | 1 |
| **Eligible ordinary rows** | **1,474,560** | **4,137,311** |

F cycles through **all** G ordinary rows. T also cycles through 2,662,751
eligible additions. Both start with the first G row of each parent, then
visit each remaining sibling once in independently shuffled order. Subsequent
cycles reshuffle all siblings and forbid immediately repeating the last row
when there is a choice. `agm005290458` (30 sites) has five G rows and no
additions; both arms cycle them identically.

Within a period the ordinary-parent visit counts differ by at most one at
every draw prefix. If an epoch crosses a round boundary, its new-round slots
come from parents not yet drawn that epoch. Every parent is visited by epoch
4 and every eligible configuration by epoch 17. At E24, 1,273,912 parents
have seven visits and 200,644 have eight. With period 24, epochs 25–48 and
49–72 repeat the first block's parent, low and mixing slots **without
resetting the configuration cursors or sibling randomness**. Thus each parent
has 21 or 24 visits at H72, not a global within-one guarantee. For the
1,073,202 triplet parents, **each** T configuration at H72 gets exactly the
seven or eight visits its sole F configuration received by E24. This per-row
match does not apply to other multiplicities or to arbitrary sliding windows.

## Check the run

Expect `[Parent]` to show `anchor=1474560 parents=1474556 period=24`, with
`eligible=1474560 excluded=2980839` for base or
`eligible=4137311 excluded=318088` for rotate. Compare `[ParentDraw]` hashes
at each epoch across arms and across blocks. This folds the ordered numeric
AGMs (MatPES sentinel `UINT32_MAX`); it does **not** prove which MatPES or
sibling row was used. Compare the native `[Draw]` frame-order hash to each
arm's own replay, and check replayed mandatory ordinals and low selections
separately. Do not require the two arms' frame-order hashes to match after
siblings enter. See [ROTATE_GAP.md](ROTATE_GAP.md) for diagnostic scope.

For a small CPU-only edge check on an approved workstation, from the checkout
with `TMPDIR` set under the private workstation home, use a fresh directory:

```sh
scratch=$(mktemp -d "$TMPDIR/parent-draw.XXXXXXXX") || exit 1
g++ -std=c++17 -O2 -pthread tools/loup_f_gate1/common/parent_draw_test.cpp \
    -o "$scratch/check" && (cd "$scratch" && ./check)
```

This needs neither data nor a GPU. It exercises parser alignment, malformed
keys, quota rejection, uneven fanout, wrap boundaries, deterministic paired
slots and uninterrupted triplet dose through three blocks. It does not replace
verification of the private files and independent replay before a campaign.
