# Job scripts

The job scripts are grouped by the section of the summary (`report/summary.pdf`) that they serve.
The number of a folder follows an earlier numbering of the sections, in which the comparison with learned distances was Section 6. It is now Section 7, and Section 6 is the residual predictor.
Sections 2 (motivation) and 3 (method) need no runs of their own.
The training jobs of the method are in `04_results/`.

| Folder | What it produces |
|---|---|
| `00_setup/` | Data download and conversion, environment checks, and the code bundle for Cloud Bursting |
| `01_problem/` | Section 1: the plateau of the goal distance (Fig. 1a) and the distance left by the first plan (Fig. 1b, Fig. 2b) |
| `04_results/` | Section 4: training and evaluation of plain, VTL and the controls (Fig. 2a) |
| `05_mechanism/` | Section 5: the two causal tests (Fig. 3), the first move, and the duration probe |
| `06_learned_distances/` | Sections 6 and 7: far goals, CRL, QRL, HILP and T2G heads, heads without negative samples (Fig. 4 to Fig. 6) |
| `07_droid/` | Section 7 (Fig. 4, bottom right) and the appendix: the DROID comparison |

Each folder has its own `README.md`.

## Which cluster runs each script?

- Scripts at the root of a folder, and in its subfolders other than `bursting/`, ran on NYU Torch (research runs).
- Scripts under `bursting/` are kits for NYU Cloud Bursting (course runs). Each kit has a chain script that submits its jobs.

## What should I know before running a script?

- The scripts keep the absolute paths of my cluster. They read and write under `/scratch/js16012`.
- On the cluster, the Torch scripts ran from one working folder (`/scratch/js16012/tmp/bypass`), and the Bursting kits ran from their own unpacked folders. The scripts call each other through those folders, not through this repository. Moving them into groups here changed no script.
- Set `HJEPA_HOME` and the Python path before use.

## Where are the filed predictions?

Each prediction was filed before its run, in a file named `<name>_prediction_<date>.md`.
The file sits in the folder of the result that it predicts.
`git ls-files 'jobs/*_prediction_*'` lists them all.
Most files also record the verdict below the prediction.
The prediction files and the status tables are working records. They are kept as they were written.
