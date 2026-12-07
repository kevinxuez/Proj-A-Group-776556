| Model | CV mean (m) | CV median (m) | CV p90 (m) |
| --- | --- | --- | --- |
| Predict mean location | 86.1 | 86.0 | |
| Course baseline checkpoint (sideways, as leaderboard) | 96.3 | 82.1 | |
| ResNet-18 regression, no aug (baseline backbone, upright, 30 epochs) | 56.4 | 51.7 | 100.1 |
| ConvNeXt-T regression, strong aug | 39.2 | 33.7 | 73.2 |
| ConvNeXt-T anchors, no aug | 36.9 | 30.2 | 70.1 |
| ConvNeXt-T anchors, strong aug | 34.4 | 27.7 | 63.4 |
| Same as main model, but random photo-level split (leaks location) | 15.4 | 11.8 | 27.4 |
