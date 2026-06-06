# Datasets

The datasets are **not** included in this repository (they are large and are
covered by their providers' terms). Download them and place the files here.

## NSL-KDD
Download from the Canadian Institute for Cybersecurity:
https://www.unb.ca/cic/datasets/nsl.html

Place the following files in this folder:

```
data/
 ├── KDDTrain+.txt
 ├── KDDTest+.txt
 └── KDDTest-21.txt
```

NSL-KDD has 41 features and five traffic classes. Individual attack labels are
mapped to {Normal, DoS, Probe, R2L, U2R} in `src/preprocessing.py`.

## CICIDS2017
Download from:
https://www.unb.ca/cic/datasets/ids-2017.html

Place the per-day CSV files (Monday–Friday) in this folder. The download is
several GB. Preprocessing drops duplicate, missing, and infinite-valued rows;
the paper additionally uses stratified sampling to roughly 500,000 flows for
computational feasibility.

> These `.txt`/`.csv` files are git-ignored (see `.gitignore`) so they are
> never committed to the repository.
