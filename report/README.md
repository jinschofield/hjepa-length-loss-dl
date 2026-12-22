# Report

This folder holds the written deliverables of the project and the scripts that draw their figures.

## What are the deliverables?

- `summary.pdf` is the 4-page summary, references included. Its source is `summary.tex` with `references.bib`.
- `appendix.pdf` is the supplementary appendix: per-seed tables, the filed predictions with their verdicts, and the material omitted from the summary for length. Its source is `appendix.tex`.
- `talk/slides_6slides_dec21.pdf` is the 3-minute talk, and `talk/script_6slides_dec21.md` is its spoken script. `talk/deck_dec21_src/` holds its source and, in `script_notes.md`, the source of each number. `talk/README.md` explains the folder.

## Which script draws each figure?

All scripts read the result files under `HJEPA_HOME/results` and the Bursting result folder, and they write into `figures/`.

| Figure | Script | Output |
|---|---|---|
| Figure 1 (the problem: plateau of the goal distance, distance left) | `scripts/make_slide_figures.py` | `figures/fig_problem_2panel.pdf` |
| Figure 2 (results: tasks solved, distance left, first-plan maps) | `scripts/make_slide_figures.py` | `figures/fig_results.pdf` |
| Figure 3 (causal tests) | `scripts/make_slide_figures.py` | `figures/fig_mechanism_tests.pdf` |
| Figure 4 (comparison with learned distances) | drawn by `talk/deck_dec21_src/gen_dl.py` | `figures/fig_beat_final4.png` |
| Figure 5 (VTL and the residual predictor) | `scripts/make_interaction_figure.py` | `figures/fig_interaction.pdf` |
| Figure 6 (VTLR against QRL in every environment, with the difference by resemblance to real robot data) | `scripts/make_env_bars_strip_figure.py` | `figures/fig_env_bars_strip.pdf` |
| Appendix figures and intervals | `scripts/make_appendix_figures.py` | `figures/appendix_*.pdf`, `figures/appendix_numbers.json` |
| Talk figures | `scripts/make_talk_figures.py` | `talk/figures/` |

`scripts/make_slide_figures.py` writes every value that it plots to `figures/numbers_slides.json`.
Each value of Figure 4 and its source file is listed in `talk/deck_dec21_src/script_notes.md`.
The older figures of earlier drafts (`schematic.pdf`, `where.pdf`, `results.pdf`) are no longer used by the summary; their scripts are kept.

`scripts/make_dec17_figures.py` also writes every value that it plots to `figures/numbers_dec17.json`.
Note that two sets of values are typed into that script as constants rather than read from files: (1) the four main intervals of Figure 3a, and (2) the causal-test values of Figure 3b.
`scripts/make_appendix_figures.py` holds the hierarchical bootstrap and the paired bootstrap over tasks.

## How do I build the report?

    python report/scripts/make_slide_figures.py
    python report/scripts/make_appendix_figures.py
    python report/scripts/make_figures.py
    python report/scripts/make_problem_figure.py
    python report/scripts/make_talk_figures.py
    cd report && tectonic -X compile summary.tex && tectonic -X compile appendix.tex

The figure scripts need the result files of my cluster.
The committed PDF figures allow the two documents to build without them.

## What are the other files?

- `scripts/make_figures.py` and `scripts/make_problem_figure.py` draw the figures of earlier drafts (`figures/problem.pdf`, `antmaze_distance.pdf`, `far_goals.pdf`, `mechanism.pdf`, `moves.pdf`, `stored_set.pdf`, `tradeoff_ablation.pdf`) and write `figures/numbers.json`. The current summary does not use these figures. However, `scripts/make_talk_figures.py` reads `figures/numbers.json`, so these two scripts run before it.
