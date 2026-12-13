# V6 final candidate

The V5 Kaggle result of 0.97677 was supplied by the team. V6 has no leaderboard measurement. The local holdout was not reused.

## Validation on 750 original images

| Method | Mean IoU | Mean recall | Score | Improved vs V5 | Worse |
|---|---:|---:|---:|---:|---:|
| V5 | 0.9894562 | 0.9950464 | 0.9911333 | 0 | 0 |
| V6 enclosed recovery | 0.9894727 | 0.9950628 | 0.9911497 | 5 | 0 |
| Wide 125 | 0.9891317 | 0.9951151 | 0.9909267 | 3 | 20 |
| Wide 160 | 0.9893059 | 0.9950876 | 0.9910404 | 4 | 13 |
| Wide 200 | 0.9894247 | 0.9950699 | 0.9911182 | 6 | 5 |

## Decision

Use V5 and fill enclosed gaps only when evidence density is below 45%, total gap area is between 0.1% and 80% of predicted area, and over 85% of gap pixels are clipped or have RGB channel range at most 3. Connectivity is measured on a fourfold reduced grid. Nearly grey objects and genuine gaps can be confused. Thresholds were chosen during validation, so the tiny gain is descriptive. No ID-specific edits.

The wide model helped simulated degradation but gave worse average results on the original images and was excluded. The stress baseline used only context predictions plus hole recovery, not the full V5 model.

## Competition predictions changed

| ID | V5 pixels | V6 pixels |
|---|---:|---:|
| 005052 | 3399936 | 5029123 |
| 005109 | 639741 | 842290 |
| 005289 | 1472707 | 1477266 |
| 005317 | 490559 | 711098 |
| 005340 | 129993 | 188528 |

All 500 images passed shape and RLE checks. With equal scoring across all 500 images, changing five can improve the mean by at most 0.01. The leaderboard subset may differ.

Reproduce from the project root with the V5 submission, archive and evidence caches using python src/final_v6.py 1. The chosen rule requires no new neural weights.

b3e9ce31a1dae5371dc1fd52381496e627bd339b994e0f0cc00899cf6fa23b46