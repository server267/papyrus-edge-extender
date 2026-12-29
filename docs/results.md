# Results

The default is a full draft for manual review. Across 48 hidden strips, median returned area was 30 mm² and median area with all four corners near the public surface was 11.6 mm². These are separate medians over the same size mix. The automatic stop retained a median 3.1 mm². The full draft gave the reviewer more such area at every site, but 36.5% of its new points fell outside the distance limit. The tests measured geometry before any human trimming. They cannot tell us how many minutes an annotator saves.

## Two locked tests

We used a seeded script to choose random edges and bends before scoring. It ranked bends by changes in the surface normal inside the seed. Each method saw the same six trusted rows. The evaluation loaded the hidden rows only after fitting.

* The first test measured the earlier CT-only follower. Its 40 sites then became development data for the joint fit.
* The second tested the joint CT + m7 follower at 48 fresh sites. Of these, 32 were on meshes also used in the first test and 16 were on two new scrolls, PHerc0358 and PHerc0846B. New seeds and targets were at least 70 level-zero voxels from earlier sites on shared scans. Joint beat snap on all 16 new-scroll sites. These are site holdouts. The registrations have local hashes, with no external timestamp.
* Neither test ran any published solver. The only baselines were our thin plate and that plate snapped to m7. CT only, joint and stopped are versions of our own tool.

| Test | Sites | Scrolls | Thin plate | Plate + m7 snap | CT only (v1) | Joint full | Stopped at 3.5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 40 | 5 | 11.36 | 12.92 | 41.04 | n/a | n/a |
| Fresh, all sites | 48 | 6 | 17.90 | 19.87 | 51.87 | 55.75 | 17.79 |
| Sensitivity excluding masked site | 47 | 6 | 18.04 | 20.15 | 52.97 | 56.73 | 18.17 |

After 47 results were visible, we amended the protocol to mark only the missing CT diagnostics on PHerc0846B bend 4 as unknown, scored its saved fit with the original metric and preserved all 47 prior records byte for byte.

### How scoring works

Both tests used the same [RectoLocalScrollSolvers CPU scorer](https://github.com/nestorvfx/RectoLocalScrollSolvers/tree/54435f432b755469c4214105037507f667dd18f9) with `surfnet.eval.score_gpu.score_surface` and `surfnet.eval.score.summary`. Its [MIT licence and copyright notice](../SCORER-LICENSE) are included.

At each hidden reference point, the scorer finds the closest point on the prediction and measures the error perpendicular to the reference surface. A lateral offset over 3 voxels or no match makes the point uncovered and gives zero credit. Otherwise, absolute perpendicular error of at most 2 voxels earns full credit. Credit falls linearly to zero at 6.5 voxels, half the assumed 13-voxel layer spacing, and stays zero beyond. Actual spacing varies. The score is 100 times mean credit across all hidden points. Each site has equal weight in the table.

### Size and timing

| Nominal strip area (cm²) | 0.10 | 0.25 | 0.30 | 0.50 | 0.75 | 2.00 |
|---|---:|---:|---:|---:|---:|---:|
| Second-test sites | 19 | 3 | 8 | 7 | 5 | 6 |
| Median seconds for both fits | 16 | 47 | 56 | 81 | 94 | 226 |

One run per site on a shared CPU server. These are sums of CT-only and joint fit times, which can include downloading chunks. Installation, rendering, scoring and manual review are excluded. The nominal tier can be smaller than the requested size when a large rectangle does not fit.

### Paired results

The intervals are 95% percentiles from 10,000 paired resamples of whole scrolls. Five or six scrolls give limited precision. Wins and losses compare identical targets.

| Comparison | Wins / losses | Mean gain in points | Interval |
|---|---:|---:|---:|
| Original 40, v1 vs plate | 36 / 4 | +29.7 | +24.2 to +39.6 |
| Original 40, v1 vs snap | 36 / 4 | +28.1 | +22.5 to +37.0 |
| Fresh 48, joint full vs plate | 43 / 5 | +37.8 | +24.9 to +49.0 |
| Fresh 48, joint full vs snap | 47 / 1 | +35.9 | +26.2 to +44.6 |
| Fresh 48, joint full vs v1 | 31 / 17 | +3.9 | -3.8 to +10.7 |

The data do not establish that joint beats v1. Joint lost all eight PHerc0358 comparisons, averaging 12.9 points below v1 there. It gained 16.6 points on PHerc0846B. Joint scored 46.55 on bends versus 64.94 on random edges. On PHerc1447 bend 2 it scored just 1.36 against 7.69 for snap. Automatic stopping scored below v1 on 47 sites and tied on one because omitted points receive no credit.

The benchmark counts a target as wrong if uncovered or if absolute normal error reaches 6.5 voxels. Misses include omissions and drift as well as possible jumps. In the original study v1 averaged 73.6% coverage and 46.9% wrong. Its review mask caught only 22.2% of wrong nodes. On all 48 fresh sites, wrong averaged 37.6% for v1, 35.2% for joint full and 80.9% for stopped. The published meshes can contain errors and may share processing history with m7.

## How much to keep

These are the locked settings on all 48 sites. The threshold and both fits stayed fixed. After seeing the results we changed the CLI default from stopped at 3.5 (17.79) to joint full (55.75). The review mask in a full draft shows exactly what stopping would discard.

| Setting | Area covered | Purity | Returned points near | Total cm² per attempt | Near cm² per attempt | Empty |
|---|---:|---:|---:|---:|---:|---:|
| Joint full | 82.5% | 77.7% | 63.5% | 0.515 | 0.295 | 0 |
| CT only | 81.5% | 74.5% | 61.2% | 0.501 | 0.273 | 1 |
| Stop at 5 | 22.4% | 94.0% | 87.0% | 0.117 | 0.100 | 1 |
| Stop at 3.5 | 13.1% | 96.1% | 90.9% | 0.066 | 0.059 | 2 |
| Stop at 2.5 | 6.9% | 98.2% | 95.6% | 0.032 | 0.031 | 4 |

* Area covered is the share of the public target area reached. Purity is the fraction of that covered area within the normal-error limit. Each reference quad splits its area between the two outward corners.
* Returned points near looks in the other direction. It counts every new vertex within 6.5 voxels of the reference surface. For the full draft that was 47,269 of 74,471. The other 27,202 (36.5%) were too far away. This pooled, reverse-direction calculation differs from the mean wrong fraction over reference sites. Stopping at 3.5 kept 9,656 near points out of 10,622 returned, down from 95.8% near on six selected development strips.
* Near area counts complete output quads with four near corners. The table gives means including empty attempts. Even with four near corners, a cell can cut across a bend. The median full draft contained 0.116 cm² of near area, compared with 0.031 cm² stopped. Two adjacent columns stayed near for at least 5 mm on 15 full drafts and no stopped drafts.

The stop removed 96.4% of distant points but also 79.6% of near points. Use the colours to prioritise inspection. Neither colour guarantees a correct winding.

## Second-test pictures

These four comparisons were chosen after scoring for illustration, separately from the registered figure list. We fixed the rule before rendering them. For both new scrolls and the lowest-numbered returning scroll, sort the eight sites by increasing joint score, breaking ties by site ID, and take the lower median (rank 4). Also include the only site where joint lost to snap.

Each comparison shows the public surface, thin plate, plate + m7 and joint full draft. The top row samples the same central crop of up to 22 × 35 hidden controls, averaging the three brightest CT values within three voxels of each surface and applying matched local contrast. The bottom row uses the same native XY slice in all columns, at the rounded median z of the public crop. Cyan is the public section, amber the proposed section. The bar is 100 voxels. Fibre texture and a continuous line on one slice cannot establish winding identity throughout a strip. Printed scores use the entire hidden strip. [Figure IDs, scores, crop coordinates and PNG digests](../examples/figures.json).

PHerc0139, rank 4. Joint 55.13, snap 14.71, plate 14.98.

![PHerc0139 random strip, matched surface texture and XY](../examples/new-0139-2-random.png)

PHerc0358, rank 4. Joint 74.88, snap 8.29, plate 7.22. CT only did better than joint on all eight sites here.

![PHerc0358 bend, matched surface texture and XY](../examples/new-0358-1-bend.png)

PHerc0846B, rank 4. Joint 54.64, snap 11.57, plate 14.52.

![PHerc0846B random strip, matched surface texture and XY](../examples/new-0846B-3-random.png)

PHerc1447, sole loss to snap. Joint 1.36, snap 7.69, plate 10.68. All three scores are low.

![PHerc1447 bend where the joint fit lost, matched surface texture and XY](../examples/new-1447-2-bend.png)

## First-test pictures

The three sites below are from the first test. PHerc0139 and PHerc0841 were also used while developing the joint fit. Their joint and stopped columns are later development runs. The manual-cut example in the README uses this same PHerc0841 site.

The PHerc0139 quick start is a favourable example. The full draft follows the public curve at z = 4218. The stopped output has visible gaps.

![PHerc0139 fibres above matching raw XY slices for the public grid, CT alone, joint full and stopped](../examples/0139-4-random.png)

On PHerc0841 the joint fit diverged. The stopped mesh kept 22 points and never reached this section.

![PHerc0841 fibres above aligned XY slices showing the public surface, v1, joint full and stopped](../examples/0841-4-random.png)

On PHerc0306B the snapped plate scored 67.86 and CT alone scored 52.45. This is the largest loss to snap in the first test.

![PHerc0306B public surface, thin plate, snapped plate and CT-only follower in a matching XY section](../examples/0306B-4-random.png)

## PHerc0211: earlier development benchmark

The five cases are from one sheet. The first two share targets. The CT column gives the original follower before the m7 experiments. We tuned our settings on these five cases, so this column is optimistic. GrowPatch, the local solver and SurfNet are published results only. None ran on our 40 or 48 sites.

| Case | GrowPatch | Local solver | SurfNet fine-tuned | Best published configuration | CT follower |
|---|---:|---:|---:|---:|---:|
| One edge | 0.78 | 48.65 | 43.51 | 48.65 | 77.70 |
| Same area plus a side | 9.67 | 79.11 | 64.71 | 79.11 | 85.88 |
| Beside the edge | 67.84 | 69.96 | 66.59 | 73.76 | 66.62 |
| 2.3 mm hole | 10.34 | 97.83 | 96.49 | 97.83 | 96.78 |
| 1.8 mm hole | 13.57 | 99.63 | 97.78 | 99.63 | 98.77 |

Source for the published columns and scorer is *RectoLocalScrollSolvers*, revision `54435f432b755469c4214105037507f667dd18f9`, supplementary section 5 and `docs/results/finetune_pherc0211/`. The PHerc0211 benchmark data are CC BY-NC 4.0. The GrowPatch column is method G in `scores_base.jsonl`. RF identifies the local solver and S5 in the fine-tuned results identifies SurfNet. The best published column includes combinations.

## Per-site evidence

| Test | Scores, area and seconds | Original per-site records | Protocol | Registration |
|---|---|---|---|---|
| First | [40 rows](../evidence/sites40.csv) | [JSON lines](../evidence/results40.jsonl) | [Text](../evidence/protocol40.md) | [Site order and hashes](../evidence/registration40.json) |
| Second | [48 rows](../evidence/sites48.csv) | [JSON lines](../evidence/results48.jsonl) | [Text](../evidence/protocol48.md) | [Site order and hashes](../evidence/registration48.json) |

[Amendment after 47 scores](../evidence/amendment.md) and [fit and result hashes](../evidence/amendment.json). The protocol and amendment are historical records. Internal directory prefixes in the operating instructions have been removed. The study harness is separate from this volunteer tool.

* Rotate the source grid by `rot` quarter turns counterclockwise. The zero-based crop starts at row `r`, column `c` and spans `seed + rows` by `cols` controls. The six seed rows precede the hidden rows. `um` is voxel size in micrometres. `pitch` is nominal spacing in voxels. `requested`, `tier` and `cm2` give requested, feasible tier and nominal grid area in cm². `target_cm2` measures the reference geometry.
* CSV scores are out of 100. `output_near_cm2` and `output_cm2` measure near and total new mesh area. `near` and `kept` count returned points. Blank means unmeasured or inapplicable. The first study did not record reverse distances or returned areas. No values have been borrowed from replays.
* `_s` gives seconds per fit stage. Snap follows plate. Stopping uses the two existing paths and had no separate timer. In the original JSON, scores are fractions and `ours` means CT only in the first test and stopped at 3.5 in the second.

## Sources

The scans, m7 arrays and first-study reference meshes come from [Vesuvius Challenge open data](https://scrollprize.org/data). See the [dataset citation](../README.md#licence-and-data) and [NOTICE](../NOTICE) for CC BY-NC 4.0 and modifications. Two new reference meshes came from separate public submissions. These links pin their revisions.

* [PHerc0358 X5c](https://github.com/l-pommeret/PHerc0358-first-letters/tree/30375c2e46e6e355eb1838dfa915671218f57b49/submissions/04_2026-11-13_X5c/PHerc0358_siteB_X5c.tifxyz) is listed as CC BY-NC 4.0 in the repository. Its native pitch was 4 voxels. Before cropping, the study retained every fifth point along each axis where the surrounding 5 × 5 neighbourhood was valid. Run `python3 -m edge_extender.thin input.tifxyz --um 9.362 -o pitch20.tifxyz` before using the joint mode. Use the output grid, with 20-voxel pitch, for spans and crops.
* [PHerc0846B](https://github.com/brkzak/Pherc0846B_submission/tree/daabe53b90654f9aa46e1512bf4bef251fd3975b/input/PHerc0846B-s20mm-b03-g08-t2-01-grow20261020153902-grow20261021205750) has no separate mesh licence stated in the repository README we reviewed. We have not verified additional reuse rights. Neither external mesh is bundled.
* The PHerc0846B name contains `grow` (eight sites) and one PHerc0841 name contains `auto_grown` (four second-test sites). These suggest automatic growth. The degree of hand correction is unknown. Agreement with such a mesh is weaker evidence than agreement with an independently checked trace. No test establishes that an extension contains readable ink.
