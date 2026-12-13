# V5 validation and submission notes

The leaderboard values supplied by the team are 0.97291 for V3 and 0.96386 for V4. V5 has no leaderboard measurement. The 500-image local holdout was kept closed.

## Paired validation results

All scores use the same 750 validation images. The three example IDs were inspected during development.

| Variant | Score | Improved | Worse | 000384 | 000167 | 003197 |
|---|---:|---:|---:|---:|---:|---:|
| v4 | 0.9910654 | 0 | 0 | 0.927052 | 0.937096 | 0.942299 |
| raw | 0.9906400 | 20 | 56 | 0.876833 | 0.947189 | 0.942299 |
| no_fill | 0.9888557 | 1 | 34 | 0.927052 | 0.941158 | 0.942299 |
| fill95 | 0.9910652 | 0 | 1 | 0.927052 | 0.937096 | 0.942299 |
| fill99 | 0.9910649 | 0 | 2 | 0.927052 | 0.937096 | 0.942299 |
| fill100 | 0.9910649 | 0 | 2 | 0.927052 | 0.937096 | 0.942299 |
| cut55 | 0.9896601 | 145 | 605 | 0.895590 | 0.935997 | 0.949460 |
| cut85 | 0.9908797 | 238 | 512 | 0.916940 | 0.937117 | 0.945856 |
| cut125 | 0.9908939 | 359 | 391 | 0.937811 | 0.935745 | 0.937956 |
| cut165 | 0.9896771 | 234 | 516 | 0.953159 | 0.927737 | 0.921919 |
| guard | 0.9910013 | 287 | 322 | 0.948603 | 0.930993 | 0.941118 |
| small_guard | 0.9910549 | 31 | 49 | 0.948603 | 0.937096 | 0.941118 |
| small_expand | 0.9908888 | 38 | 94 | 0.927203 | 0.937096 | 0.944036 |
| all_edges | 0.9909890 | 1 | 5 | 0.927052 | 0.987988 | 0.942299 |
| v5 | 0.9911333 | 1 | 0 | 0.927052 | 0.987988 | 0.942299 |

Raw skips both the neighbourhood filter and saturation recovery. No_fill keeps the filter. Fill variants change perimeter support percentages. Cut variants change the uint8 threshold. Guard requires a Phase value of 165 or GridNet support at 25 outside recovered areas. Small variants target predictions covering less than 1% of the image. Small_expand admits pixels with Phase at least 55 and GridNet at least 90. All_edges blocks recovery on any frame contact.

## Case diagnostics

| ID | Variant | FP | FN |
|---|---|---:|---:|
| 000384 | raw | 1261 | 28 |
| 000384 | no_fill | 669 | 28 |
| 000384 | v4 | 669 | 28 |
| 000384 | v5 | 669 | 28 |
| 000167 | raw | 2638 | 8734 |
| 000167 | no_fill | 2547 | 10001 |
| 000167 | v4 | 18626 | 595 |
| 000167 | v5 | 2547 | 628 |
| 003197 | raw | 8 | 141 |
| 003197 | no_fill | 8 | 141 |
| 003197 | v4 | 8 | 141 |
| 003197 | v5 | 8 | 141 |

## Selection and limitations

V5 uses V3 when its sparse completion adds at least 5% area relative to V2. This selected 0 of 750 validation images and 64 of 500 competition images. The other images use Phase at 105/255, blocking saturation recovery on components that meet at least two image edges. The sparse branch cannot be judged from the aggregate validation result. The corner rule was motivated by 000167 and may suppress genuine edits touching two sides.

64 masks differ from V4. All 500 predictions passed dimension, RLE and ID checks.

Run src/v5_ablation.py for paired ablations, src/cache_v5.py for Phase competition predictions, then src/v5.py val and src/v5.py export from this workspace with the existing V2 to V4 caches, context diagnostics and submissions.
