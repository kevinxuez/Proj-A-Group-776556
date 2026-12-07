# Image2GPS — CIS 4190/5190 Fall 2026, Group 776556

Predict where on Penn's campus (33rd & Walnut to 34th & Spruce) a photo was
taken, as `[latitude, longitude]`. Leaderboard metric: mean Haversine
distance in metres (course baseline: **63.41 m**).

**Results:** see [`results/ablation_table.md`](results/ablation_table.md) and the report in [`report/`](report/).
**SlideShow:** https://docs.google.com/presentation/d/1lx1WtcAOvX69CMvZnOnXUJPpGPCQBlD7-hjO73uwnGk/edit?usp=sharing
## Repository layout

| Path | What it is |
| --- | --- |
| `submission/` | Leaderboard files: `model.py`, `preprocess.py`, `model.pth` |
| `data/build_dataset.py` | Raw iPhone photos → cleaned dataset (`dataset/metadata.csv` + upright 1024 px images) |
| `data/upload_hf.py` | Pushes the dataset to Hugging Face |
| `dataset/` | `metadata.csv` and the dataset card; images are on Hugging Face |
| `train.py` | Location-grouped 5-fold cross-validation, robustness suite, final training |
| `scripts/run_ablations.sh` | Every model comparison in the report |
| `analysis/reference_baselines.py` | Mean-location and course-baseline reference numbers |
| `analysis/make_figures.py` | Report and video figures (`figures/`) |
| `demo.py` | Video demo: predict photos and plot guess vs truth |
| `results/` | Per-experiment `summary.json` and out-of-fold predictions |
| `report/` | Report source (`report.tex`) and PDF |
| `eval_project_a.py`, `*_template.py`, `tested baseline/`, `train/` | Course-provided files (unchanged) |

## Reproduce

```bash
# Python 3.12, torch 2.9.1 (+CUDA for training), torchvision, numpy, pandas, pillow, scikit-learn, matplotlib
python data/build_dataset.py --raw <photo folders...> --out dataset      # or download the HF dataset into dataset/
python analysis/reference_baselines.py --raw <photo folders...>
bash scripts/run_ablations.sh                                           # ~80 min on an RTX 4050 laptop GPU
python train.py --folds all --tag final --save submission/model.pth     # final model on all 703 photos
python analysis/make_figures.py
# local leaderboard check (CPU), on the course's starter photos:
python eval_project_a.py --model submission/model.py --preprocess submission/preprocess.py \
       --weights submission/model.pth --csv train/metadata.csv
```

## Method in one paragraph

ImageNet-pretrained ConvNeXt-Tiny, fine-tuned end to end. The head scores 48
location anchors (k-means centres of the training GPS points), and the
prediction is the softmax-weighted average of the anchors, in metres. It is
trained with a soft cross-entropy (Gaussian over distance to each anchor,
σ = 20 m) plus a direct distance loss. Augmentation simulates the test set's
distribution shifts (lighting, dusk/night, blur, tilt, occlusion, crops).
Validation holds out whole location groups (photos within 25 m), so it
measures performance at places the model has never seen. Both `preprocess.py`
and training rotate photos upright using the EXIF orientation tag; the course
baseline skips this and sees iPhone photos sideways.
