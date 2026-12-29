# papyrus-edge-extender

Grows a traced papyrus surface (tifxyz) a bit past its edge, on a CPU.

Segments often stop right where the writing carries on. This takes the last six rows of an existing segment, follows the sheet through the CT (with help from the m7 surface prediction) and writes a new tifxyz with the extra strip added.

On 48 hidden test strips from six scrolls it scored 55.7 out of 100 with the [RectoLocalScrollSolvers](https://github.com/nestorvfx/RectoLocalScrollSolvers/tree/54435f432b755469c4214105037507f667dd18f9) scorer, against 17.9 for a thin plate fitted to the same edge. About a third of the new points still ended up off the sheet, so the output is a draft for somebody to check and trim. See [Results](#results).

![PHerc0139 example](examples/new-0139-2-random.png)

*PHerc0139. Columns: public surface, thin plate, plate snapped to m7, this tool. The bottom row is the same XY slice each time, public surface in cyan and the proposal in amber.*

## Quick start

Python 3.12 on macOS or Linux. No GPU, no account. The example downloads about 55 MB of CT and m7 chunks.

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install --only-binary=:all: -r requirements.txt
python3 tests/test_extend.py

SCAN=https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr/0
./extend seed.tifxyz "$SCAN" -d down --steps 12 --full -o grown.tifxyz
```

This adds 300 points (0.10 cm²) below the seed and takes about a minute on a laptop. Open `grown.tifxyz/preview.png`: cyan is the edge you started from, grey and amber are new. Amber is where the tool doesn't trust itself (39 points here). Grey can be wrong too.

Now check it against the CT:

```sh
python3 -m edge_extender.sections grown.tifxyz "$SCAN" --z 4217 4218 4219 -o sections
```

Each picture in `sections/` shows the slice on its own and again with the mesh drawn in (cyan = seed, amber = new). Follow the same papyrus band across the join. If the amber line jumps a gap, hops to the next layer or runs through missing data, the draft is wrong from there on. One slice doesn't prove much, so try a few more z values across the range the command prints.

## Trimming

1. Copy `preview.png`, draw a solid red line (#FF0000) through the first points you want gone and save it as `marked.png`, same size.
2. Run `python3 -m edge_extender.trim grown.tifxyz marked.png -o trimmed.tifxyz`

Everything the line touches and everything further out is removed. The input is left alone and you get a new tifxyz with its own preview.

![trim example](examples/trim.png)

*PHerc0841: the draft drifts away from the public trace at the upper left. The red line cuts it back to the first three new rows.*

## Options

| | |
|---|---|
| `-d up/down/left/right` | which edge of the grid to grow |
| `--steps N`, `--mm X`, `--area-cm2 X` | how far to go. Start small. |
| `--span A B` | use only part of the edge (rows or columns A to B-1) |
| `--full` | keep everything and flag the doubtful points (default) |
| `--stopped` | drop the flagged points. If nothing is left, the seed is written unchanged and the exit code is 2 |
| `--risk 2.5` | flag more readily (default 3.5) |
| `--ct-only` | ignore m7. Use it when there is no m7 for the scan, the edge is ragged or the grid pitch isn't 20 voxels |
| `--m7 URL`, `--um 9.362`, `--cache DIR` | m7 location, voxel size and chunk cache, when they can't be guessed |

Input is a tifxyz folder (local, or a public HTTP folder) and the level-0 OME-Zarr of the same scan (Zarr v2, uint8). The CT + m7 fit needs a 20-voxel grid and six complete rows along the edge. For a pitch-4 mesh, run `python3 -m edge_extender.thin in.tifxyz --um 9.362 -o pitch20.tifxyz` first, or use `--ct-only`.

Next to the mesh, the output folder holds `review.png` (the flag mask), `approved.png`, `abstained.png`, `confidence.tif` (relative, not calibrated) and `run.json`. Downloaded chunks go to `cache/` beside the tool and can be deleted at any time.

## Results

Tested on strips that were hidden from the tool, at sites picked by a seeded script before anything was scored. Scores are out of 100 and come from the scorer of [RectoLocalScrollSolvers](https://github.com/nestorvfx/RectoLocalScrollSolvers/tree/54435f432b755469c4214105037507f667dd18f9).

| | sites | thin plate | plate + m7 | CT only | CT + m7 |
|---|---:|---:|---:|---:|---:|
| first test (5 scrolls) | 40 | 11.4 | 12.9 | 41.0 | |
| second test (6 scrolls) | 48 | 17.9 | 19.9 | 51.9 | 55.7 |

"CT + m7" is what the tool does now. The first test was run with the earlier CT-only version.

Things to know before relying on it:

- 36.5% of the new points of a full draft were more than 6.5 voxels from the reference surface. The median draft was 30 mm²; the median area that really was near the reference was 11.6 mm².
- The automatic stop removes most of the bad points but also about 80% of the good ones. It scored 17.8, no better than the plate. That is why the full draft is the default and why a person has to look at it.
- CT + m7 is not clearly better than CT alone: +3.9 points, 95% interval -3.8 to +10.7. On PHerc0358 it was worse on all eight sites.
- The baselines are two simple methods of our own. GrowPatch and the published solvers were not run on these sites.
- The settings were tuned on five PHerc0211 cases. We never measured how much time it saves a person.

Full tables, the failures, pictures and per-site records are in [docs/results.md](docs/results.md).

Per-site records and the test protocols are in `evidence/`.

## Licence and data

Code is MIT ([LICENSE](LICENSE)). The seed and the pictures come from the [Vesuvius Challenge open data](https://scrollprize.org/data) and are CC BY-NC 4.0; see [NOTICE](NOTICE) and the [sources](docs/results.md#sources).

The seed is a crop of [PHerc0139 w043](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0139/segments/20260112000000-w043_2026011217/mesh/20260112000000-on-20250728140407-9.362um.tifxyz/meta.json): rotate each XYZ image 90° counterclockwise and take zero-based rows 291-296 and columns 77-101.

The data provider asks for this citation:

> Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà, Johannes Rudolph, Paul Tafforeau, Alessandro Mirone, Paul Henderson, Hendrik Schilling, Forrest McDonald, David Josey, Youssef Nader, C. Seth Parker, W. Brent Seales. Vesuvius Challenge - CT Scans of Herculaneum Papyri . Vesuvius Challenge.
