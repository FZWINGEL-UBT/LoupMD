# Large cells: measurement records

Repository record behind [`docs/guide/large-cells.md`](https://github.com/FZWINGEL-UBT/LoupMD/blob/release/v1/docs/guide/large-cells.md).
The guide carries the current figures; this file keeps the runs, the plans and the history they come from. It is not
part of the site.

## Sources

- `docs/validation/capacity.md`: the RTX 5060 Ti tables for OMAT-0 medium and small (measured 18 November 2026; the
  1,080,000-atom row after the skip-chain fold, 22 November 2026). Planned and peak device memory, pinned host memory,
  call times, first-call times and plan times.
- `docs/validation/release-0.0.8.md`: the 0.0.8 checks, including 20,480,000 OMAT-0 medium atoms with the layer state on
  the device and the POLAR-1-M and POLAR-1-S chunked figures.
- `plans/tiled-modes.md` (sections 12.8 to 12.20, 9-10 December 2026): the tiled-mode census. Named by section below.
- `CHANGELOG.md`, 0.0.7 and 0.0.8: fold gains and the wavefront and POLAR-1 changes.

## Current figures and what they rest on

| Figure in the guide | Record |
|---|---|
| 121,945 atoms run whole | `capacity.md`, OMAT-0 medium |
| 1,080,000 atoms with the folded state on the device, 27 tiles of 49,152, 1.985 s | `capacity.md`, 22 November note |
| 20,480,000 OMAT-0 medium atoms ran in tiles, about 38 to 40 s per force call | `plans/tiled-modes.md` 12.20: default device plan 38.4 to 39.6 s |
| 20,480,000 OMAT-0 small atoms, 24.5 s per force call | `capacity.md`, OMAT-0 small |
| 3.4M OMAT-0 atoms, host pool 8,815 to 6,406 ms per call | `release-0.0.8.md`, cap 16,384 |
| 26.8M OMAT-0 atoms on an RTX 4000 Ada, host pool equal to the device plan | `release-0.0.8.md`; `plans/tiled-modes.md` 12.18 (66,555 to 59,190 ms) |
| POLAR-1-M 110,592 NaCl atoms on the device, 262,144 with the layer state in host memory | `CHANGELOG.md` 0.0.8; `release-0.0.8.md` |
| POLAR-1-M 46,656 atoms: 9.0 GB against 10.5 GB on the card; about 1.6 s per call with host state | `CHANGELOG.md` 0.0.7; `plans/tiled-modes.md` 12.9 (1.68 to 1.56 s after the host pipeline) |

## Plans and limits (not runs)

- 29,160,000 OMAT-0 medium atoms planned on the RTX 5060 Ti with the wavefront's host pool (122 B of device memory per
  atom, 22.8 GiB pinned), not run (`plans/tiled-modes.md` 12.14). The host pool is taken only where the device state
  does not fit.
- 135,000,000 atoms planned on an RTX 4000 Ada with 250 GB of host memory (108 B per atom, 123 GiB pinned), not run
  (12.14). 40,000,000 OMAT-0 medium planned on leto and 109,760,000 on a Colab A100-SXM4-40GB (12.13); no record calls.
- Device-state record before the thinner layers: 13,720,000 OMAT-0 medium atoms (12 B per tile row, 830 B per atom of
  device state; 12.8). Thinner wavefront layers then raised the record to 20,480,000 (12.10).
- 12,301,875 OMAT-0 medium atoms were refused at 18 November 2026 (`capacity.md`, 11.9 GiB against 11.8 GiB allowed).
  That was before the later changes; the current limit is not measured.

## Fold gains

Against the same order without the fold (`plans/tiled-modes.md`, 12.2 and 12.3; `CHANGELOG.md` 0.0.8):

| Order | OMAT-0 medium | MACE-MH-1 |
|---|---|---|
| Plain, device state | 0.943 of the unfolded time | 0.869 to 0.876 |
| Wavefront, device pool | 0.963 at 1,081,600 atoms | 0.851 at 80,000 atoms |
| Host state | 0.968 at 320,000; 0.977 at 1,080,000 | 0.833 at 320,000 |
| Wavefront host pool | not separately recorded | 0.631 at 80,000 atoms (12.3) |

The fold gains are for this card (RTX 5060 Ti). They are not gains over the host state or the wavefront: the folded and
unfolded orders are compared within the same order.

## Other tiled-mode records

- Host pool packing and slack (12.18): 3.4M atoms 8,815 to 6,710 ms. Ring of four slots (12.19): 6,737 to 6,406 ms.
- Default plan against larger caps (12.20): host pool at cap 24,576 for 20,480,000 atoms gave 38.0 s against 38 to 40 s
  for the default device plan, first call 113 to 129 s against 66 to 71 s, and 20 GiB pinned: not taken.
- The 1,080,000-atom folded plan: 3.6 to 3.9 s first call against 7.0 to 7.1 s before the fold, kept call 1.985 s
  against 2.091 s (`capacity.md`).
