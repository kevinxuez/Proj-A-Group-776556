---
license: cc-by-4.0
task_categories:
- image-classification
- other
tags:
- geolocation
- image2gps
- penn
- cis5190
pretty_name: Penn Engineering Quad Image2GPS (Group 776556)
size_categories:
- n<1K
configs:
- config_name: default
  data_files:
  - split: train
    path:
    - metadata.csv
    - images/*.jpg
---

# Penn campus Image2GPS dataset (CIS 4190/5190 Fall 2026, Group 776556)

703 street-level photos of Penn's campus, inside the course test region
(33rd & Walnut to 34th & Spruce), each labelled with the GPS location where
it was taken. Collected by our team on December 6, 2026 for the Image2GPS
final project. Every photo was taken by our team; no images come from other
teams or past semesters.

## Collection protocol

- One iPhone 15 Pro Max, main 1x lens (24 mm equivalent), no zoom, phone
  held upright, Location Services enabled for the Camera app.
- Walkways and sidewalks only, following the course protocol: at a spot,
  stand still and take several photos while rotating (1-9 views per spot,
  about 400 distinct spots).
- One session, 3-5 PM, overcast, late autumn (leaves down, wet pavement in places).

## Curation

| Step | Photos affected | What we did |
| --- | --- | --- |
| Orientation | all 703 | iPhone JPEGs are stored sideways with an EXIF orientation tag; we rotated every photo upright and removed the tag |
| Resize | all 703 | long side 1024 px (originals 5712 x 4284), JPEG quality 92 |
| Missing GPS | 17 (IMG_7462-7478) | the phone had no location fix for about a minute; location interpolated linearly in capture time between IMG_7461 and IMG_7479 (26 m apart) |
| GPS outside region | 1 (IMG_7373) | first photo of the walk, before GPS settled (about 45 m west of 34th St); replaced with the location of the next photo in time |
| Duplicates | 0 | checked by file hash |

The `gps_source` column records which label each photo has: `exif` (685),
`interpolated` (17), `estimated` (1).

## Columns (`metadata.csv`)

| Column | Meaning |
| --- | --- |
| file_name | image path, relative to this folder |
| Latitude, Longitude | label in degrees (WGS84) |
| gps_source | exif / interpolated / estimated |
| gps_accuracy_m | phone-reported horizontal accuracy (median 14 m) |
| heading_deg | compass direction the camera faced, from EXIF |
| timestamp | capture time (local, UTC-5) |
| device | camera model |
| group | location group: photos within 25 m of each other (41 groups) |
| fold | cross-validation fold 0-4; whole groups are assigned to one fold, so near-identical views of one spot never appear in both training and validation |

## Use

```python
from datasets import load_dataset
ds = load_dataset("<this repo id>", split="train")
```

Code, model and report: https://github.com/kevinxuez/Proj-A-Group-776556
