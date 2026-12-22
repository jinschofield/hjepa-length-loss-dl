# DL talk, seven slides: notes for the script (conditions and extra numbers; not spoken)

The script is `script.md`. The slides are `export/slides_7.pdf` (one page per slide) and the Slides deck that is built from
Every number below is in `report/summary.tex` of the DL repository, or in
the appendix (`report/appendix.pdf`). Unless I state otherwise:
50 tasks per task set, three training seeds (42, 43, 44), three planner seeds (42, 43, 44), and 95% hierarchical bootstrap
intervals over training seeds and tasks.

Words that I use in the talk, in plain terms:
- A macro-action u is one latent action of the upper level. It encodes a segment of real actions.
- A waypoint is one imagined state of the upper level. The lower level plans to reach it.
- "The first plan ends far from the goal" means the following: the end of the plan that the planner picks first is still far from
  the goal, measured in the planner's own distance. The summary calls this "plans stop short".
- "Plain" is H-JEPA with a fixed segment length of 2.
- "Both" is the length loss together with the residual predictor.
- The residual predictor is the predictor from my CV project. It predicts the change of the state, and the previous state is copied forward.

Colors on every chart: plain is orange, the length loss is teal, QRL is blue, "both" is dark navy, and a privileged diagnostic or a
reference is gray. A hollow bar is the same model with a restriction.

## Text that was cut from the slide faces (19 Dec)

The speaker says the words, and the slide shows the picture. Each face has at most 30 words (slide 6: at most 40), counted by
`count_face_words.py` (the title, the footer, axis tick labels, bar value labels and single-letter symbols are not counted).
Everything that was cut is in the speaker notes of its slide, after "Sources / if asked:" (`CONDITIONS` in `script.py`), and below.
- Slide 1: the sentence "The planner of the upper level scores a plan by the latent distance from the end of the plan to the
  goal", and the label "macro-actions u" of the MPC drawing.
- Slide 2: the unit lines (across: share of a whole task; up: 1 = two unrelated states), the long band label ("the planner cannot
  tell these distances apart"), the diagonal reference, the 21% / 70% sentence, the note "Plain H-JEPA, real tasks", the strip.
- Slide 3: "CRL, QRL, HILP, T2G", "the length loss", "at planning time", the two evidence lines (2.90 s / 3.54 s against 1.40 s;
  26.7% against 66.7%), and "training only" in the dashed box (the bullet says "one small training head").
- Slide 4: the bullet lists beside the formulas (length fixed at 2; length sampled from 1, 2 and 3; the length is an input to the
  predictor; a length head predicts the length). The label "length held at 2 when planning" stays.
- Slide 5: "3 training x 3 planner seeds", "Cube, Push-T: the 95% interval includes 0", "Scene: one training seed",
  "AntMaze, length 2 only: 68 to 14 and 68 to 12, below plain", the question line, and "the search reaches the goal anyway".
- Slide 6: the seed conditions (AntMaze three training seeds; the others training seed 42; far-goal chart training seed 42),
  "Push-T: the difference is within seed noise", "five cells" and "three doors", "blue = plain with that head", the unit line of
  the right chart, the takeaway on 99-100% of the far goals in FourRoom, and Future Work.

## Slide 1: Title and set-up

- Title: "Going the Distance: Remedying Near-Sightedness in World Models" (the title of the summary, changed on 21 Dec from "Can We Teach World Models Distance Innately?"). Course: DS-GA 1008, doctoral track.
- The drawing of the two levels is the drawing from my CV talk. The macro-action is written u here, as in the summary.
- "MPC at level 2" is a schematic. The planner searches the latent actions of the upper level by gradient descent on the latent
  distance to the goal. As in HWM, each candidate starts from the mean and the spread of a stored set of 4,000 real latent actions,
  and every step is clipped to the 2-98% range of that set.
- The planner of the upper level has one measure of progress: the latent distance from the predicted end of the plan to the goal.
- If asked whether two levels help: in FourRoom, a single-level LeWM with a flat planner solves 14.0%, and plain H-JEPA with two
  levels solves 70.0%. Cube (28.9 against 43.1%) and AntMaze (22.7 against 35.1%) also gain. Push-T and Scene do not. The
  single-level models use their own training recipe, so this is not a matched ablation.

## Slide 2: Problem

- Left chart (a line chart). It is panel (b) of Figure 2 of the summary, redrawn for AntMaze and FourRoom. The same files and the same
  normalisation are used as in `report/scripts/make_dec17_figures.py` (lines 62 to 69), which draws `report/figures/where.pdf`.
  (`make_problem_figure.py` draws the older `problem.pdf`, not this panel.) The data are extracted by `extract_flat_curve.py` into
  `flat_curve.json`, and `gen_dl.py` reads that file.
  Files: `/scratch/js16012/hjepa_home/results/diag/levelflat_ant_d16.json` and `levelflat_fourroom_d16.json` (entries "L2", "L2/..."
  of "main": three training seeds of the plain model), and `/scratch/js16012/tmp/bypass/levelflat/levelflat_summary_d16.json`.
  Across: the real distance to the goal, divided by the real range of one task (`own_range_real`), so "whole" is one whole task.
  Up: the latent distance of the upper level, divided by its plateau, so 1 is the distance between two unrelated states. The curve
  is the mean over the three training seeds.
- What the curves show. AntMaze reaches 0.95 at 0.26 of a task, and FourRoom at 0.34 of a task. From 0.35 of a task to a whole
  task, AntMaze stays between 0.97 and 1.06, and FourRoom between 0.89 and 1.02. The gray band marks this range (0.35 to 1). The
  spoken "about a third of a task" is this 0.35.
- An earlier version drew a thin gray diagonal ("a distance that tracks progress"). It is removed: its slope was a convention,
  not data. The 1 on the vertical axis (dashed line) is the distance between two unrelated states; the slide does not say so.
- Push-T, Cube and Scene are in the summary's panel and not on the slide. The curve of Push-T reaches a plateau as in the mazes (0.95 at 0.40 of a task).
  Cube reaches 0.65 and Scene 0.10 at a whole task, so their curves do not reach a plateau.
- Not on the slide any more (in the speaker notes): expert trips, plain model, one macro-step before the goal, AntMaze: 21% of the real distance is left,
  and the planner sees 69-71% of its distance to the goal (training seeds: 71 / 70 / 69; the slide shows the mean, 70%).
  FourRoom: 16% is left, and the planner sees 65-66%. Two or more macro-steps before the goal, the planner sees 94% or more.
  This is a different measurement from the curve (shares of the distance that is left), so it is not a point on the curve.
  Every task starts on the plateau, and the search stops after about thirty gradient steps.
- Right chart. The share of the way to the goal that the first plan leaves, measured in the planner's own distance, median of 50
  real tasks: AntMaze 83%, FourRoom 77%. Plain model, training seed 42 (the only plain seed with planner logs), planner seed 42.
  A lower value is better. Push-T 22% and Cube 7%: there, the plans arrive. Scene has no log.

## Slide 3: Motivation

- The known remedy. Singh, T2G (Yu and Ye, 2026), TEMPO and TRM replace the latent cost with a learned temporal metric. The heads
  that I compare are CRL (Eysenbach et al., 2022), QRL (Wang et al., 2023), HILP (Park et al., 2024) and T2G.
- "The planner must run a second model": the head is evaluated for every candidate at planning time.
- "It is trained on hindsight goals": all heads train on hindsight goals from the same offline data.
- "Its training needs negative samples": these are pairs that the training pushes apart. CRL uses in-batch goals, QRL uses random
  pairs, HILP uses random goals, and T2G uses a farther state of the same clip.
- Evidence (in the speaker notes, not on the slide). One search call of the upper level takes 2.90 s with QRL and 3.54 s with T2G, against 2.36 s for
  plain and 1.40 s for the length loss (AntMaze). A head that is trained on positive pairs within one episode solves 26.7% of the
  far goals in AntMaze (five cells), against 66.7% for QRL. The summary says that such pairs "do not stitch": the head cannot join
  pieces of different episodes.
- This work: the length loss adds one MLP head and a cross-entropy term during training. At planning time there is no added model.
  It uses no negative samples.

## Slide 4: Method

- The length loss. The segment length is sampled uniformly from {1, 2, 3}. A length head (an MLP with one hidden layer) predicts the
  length from the state and u, with a cross-entropy term of weight 0.1. The length is also an input to the predictor. The plain
  model uses a fixed segment length of 2. The upper level is trained on a frozen, pre-trained level 1. At planning time, the length
  input is held at 2.
- Prior work. HWM (Zhang et al., 2026) trains its high level on segments of random length in some environments, and it is the source
  of the stored set of latent actions and of the clipping. H-JEPA (Zhang et al., 2026) names variable durations as future work.
  The released H-JEPA has neither the length input nor the length head. My addition is the length head and the length input in a
  hierarchy of separate latent spaces.
- If asked about the control without the loss (varied lengths, head weight 0): 43.6% in AntMaze, a gain of 8.4 points. This is less
  than a third of the mean gain of the length loss.

## Slide 5: Results and mechanism

- Left chart: tasks solved, plain then length loss, gain [95% interval]. 3 training seeds x 3 planner seeds. A higher value is better.
  AntMaze 35.1 to 64.2, +29.1 [+9.8, +48.4] (per training seed +9, +29, +49);
  FourRoom 70.0 to 88.7, +18.7 [+8.0, +30.9] (per training seed +31, +10, +15);
  Cube 43.1 to 49.8, +6.7 [-1.8, +16.0]; Push-T 39.3 to 37.1, -2.2 [-10.7, +5.6]; both intervals include 0;
  Scene 49.3 to 40.7, -8.7 [-16.7, -1.3], training seed 42 only.
  With three training seeds, a t-interval over the gains per seed still includes 0. The consistency per seed is the stronger evidence.
- Right chart: the two interventions, FourRoom, planner seed 42 ONLY, three training seeds. This is why plain is 66 here and 70 in
  the left chart, and why the length loss is 91 here and 89 in the left chart. Both unit lines state the condition.
  (1) Plain with a position read-out that is added to the planner's score: 66 / 72 / 60 (mean 66.0) to 100 / 100 / 100.
  The read-out is a probe that is fitted on training episodes with privileged position labels. It is a diagnostic, not a method.
  Its term is scaled to equal the latent term at the start of the search. In the script I call it "a distance that is read from
  the true position".
  (2) The length-loss model restricted to its own length-2 codes: 100 / 86 / 88 (mean 91.3) to 84 / 58 / 70 (mean 70.7), near plain.
  AntMaze: the read-out raises plain from 35.1 to 83.3% (three training seeds), above the length loss at every seed.
  With length-2 codes only, AntMaze falls from 68 to 14% and from 68 to 12% (training seeds 43 and 44, planner seed 42). This is
  below plain, so the restriction also harms the model in another way. The run of training seed 42 is pending.
- The answer to the title. I say "not yet": the plateau of the measured distance to the goal remains, and the search reaches the goal anyway.
  The curve is the same for plain, for the control without the loss and for the length loss, within 0.03.
  What changes is the search. As a share of one real macro-step, its first move grows from 0.42 to 0.87 in AntMaze and from 0.87 to
  1.08 in FourRoom. The share of first plans that land on the goal grows from 39% to 89% and from 43% to 87% (offline search).
  The share of the way that the first plan leaves falls from 83% to 11% in AntMaze and from 77% to 8% in FourRoom.
  A hypothesis that is under test, and that I do NOT state as a result: the length loss teaches the model how far a move goes, not
  how far the goal is. A probe test is running.

## Slide 6: Comparison and takeaways

- Left chart: both (the length loss with the residual predictor) against plain with a learned distance. A higher value is better.
  All numbers are in Table 1 or in Section 6 of the summary.
  AntMaze, normal goals, three training seeds: both 69.8%, plain + QRL 82.0% (Table 1). Plain is 35.1% and the length loss 64.2%.
  Cube, training seed 42: both 64.0%, plain + T2G 44.7%, paired difference +19.3 [+9.3, +29.3] (Section 6). Plain with any head
  solves 27.3-48.0% in Cube.
  Push-T, training seed 42: both 43.3%, plain + T2G 48.7%. The paired difference is within seed noise (Section 6).
  AntMaze, far goals (five cells), training seed 42: both 28.7%, plain + QRL 68.7% (Table 1).
  Not on the chart: FourRoom, normal goals: both 100%, plain + QRL 100% (Table 1). AntMaze at training seed 42: both 72.7%,
  plain + T2G 78.0%, within seed noise.
- Right chart: far goals in FourRoom (three doors), training seed 42, three planner seeds. A higher value is better.
  Latent cost: plain 1.3%, both 68.0%. QRL added to the latent cost: plain 45.3%, both 62.7%. QRL as the only cost: plain 87.3%,
  both 100%. (Table 1 and Section 6.)
  Thus both with the latent cost (68.0%) is ahead of plain with QRL added to the cost (45.3%), and behind plain with QRL as the
  only cost (87.3%). The gain of QRL depends on how QRL enters the cost: +42.0 [+30.0, +54.0] for plain.
  Paired by task, both minus plain with QRL as the only cost: +12.7 [+5.3, +22.0]. Thus most of the result at far goals is the
  learned cost itself. The length loss alone: 0.7%.
- "99-100% (three training seeds)" in the takeaways: both with T2G as the only cost solves 99.3% at training seed 42, and 100% and
  99.3% at seeds 43 and 44. Both with QRL as the only cost solves 100% at training seed 42. Plain with T2G: 39.3%.
- The summary of the comparison, in both directions: both is ahead in Cube, and at the far goals in FourRoom when the head is
  added to the cost. Both is behind in AntMaze (normal and far goals). Push-T is a tie, and FourRoom at normal goals is 100% for each.
- The other drawbacks of a learned distance (Section 6 of the summary). The two with numbers on slide 3 are the search time and
  the negative samples; see the notes of slide 3. No head gains in manipulation (training seed 42): plain with a head solves
  27.3-48.0% in Cube (both: 64.0%) and 42.7-47.3% in Scene (plain: 49.3%).
- Future work, and what did not work. I add stitched positives: pairs across episodes, joined where the latent puts two states
  within one median macro-step. With the combination, this head does not exceed the best QRL cell in any environment (training
  seed 42). AntMaze: 75.3% against 85.3% for plain + QRL. Far goals in FourRoom: 83.3%, above QRL added to the cost (62.7%) and
  below QRL as the only cost (100%).
- Gains of the length loss alone (no longer on the slide): +29 points in AntMaze and +19 in FourRoom.
- The combination has a cost near goals: FourRoom, one door, 62% against 84% for plain (planner seeds 42 and 43).

## Likely questions

- Does the length loss repair the distance? No. The curve of the distance is the same within 0.03. The search makes bigger first
  moves and starts wider: the start noise over all lengths is 3.3 times (AntMaze) and 1.8 times (FourRoom) that of the length-2 codes.
- Why is there no gain in Push-T and Cube? Their first plans already arrive (22% and 7% of the way left). At Push-T goals that
  are 200 steps ahead, plain falls to 20.0% and the length loss holds 33.3% (+13.3 [+3.3, +22.7], training seed 42).
- Why does Scene lose? I have one training seed (49.3 to 40.7%) and no planner log, so I cannot say.
- Is HWM not the same idea? HWM trains on segments of random length. The length input and the length head are my additions.
- Why not use QRL alone? It solves more tasks in AntMaze. It needs a second model at planning time, hindsight goals and negative
  samples, and it does not gain in Cube or Scene.
- Is bigger stored moves alone the cause? No. In Push-T the stored moves also grow (0.27 to 0.51), and success does not.
  The plain model with the stored set of the length loss falls in FourRoom, from 66 to 42%.
- Why not the lower level? Its plan to the next waypoint leaves only 9-27% of the way, although its distance reaches the same plateau.
- Compute: the length loss adds one MLP head and a cross-entropy term. The 12 distance heads trained in one job of 5.4 A100-hours.

## Timing

Spoken words are counted with numbers in their spoken form (`count_spoken.py` beside the deck source). A slide change is charged
2 seconds. The limit is 3:00 at 130 words per minute.

## Left out of the spoken script (on the slide or in these notes only)

The plainer sentences are longer, so I say fewer things. Each item below is on a slide or in these notes.
- The question of the title as an opening sentence (the title is on slide 1).
- The lower level (its encoder and its predictor), and the statement that a macro-action encodes a segment of real actions (drawn on slide 1).
- The numbers 21% and 70% (the line under the chart of slide 2), and the 77% of FourRoom (on the chart).
- The direction "lower is better" for the right chart of slide 2 (stated under the chart).
- Hindsight goals, the search times and the positive-pairs result (on slide 3 only).
- The credit to HWM for segments of random length (footer of slide 4, and these notes).
- The statement that the length is held at 2 at planning time (on slide 4 only).
- The separate results for Cube, Push-T and Scene; I say "the other environments do not gain" (the chart and its notes show that Scene loses).
- The words "with privileged labels" (marked on slide 5), and the result that AntMaze falls below plain under the restriction to moves of length two (a note on slide 5).
- Every number of the left chart of slide 6, the far goals in AntMaze, and the bars "QRL added to it" of the right chart.
- The direction "higher is better" for the two charts of slide 6 (stated on the slide, and said once on slide 5).
- The stitched positives (slide 6, Future Work), and the words "from my CV project" for the residual predictor.

## Visuals added on 19 Dec (second pass) and their data

- Slides 2 and 5, FourRoom maps (`assets/map_plain.png`, `assets/map_lenloss.png`). Made by `make_maps.py` from `/scratch/js16012/hjepa_talks/demos/data/demo2_arrays.npz` (written by `demos/src/demo2_extract.py`; described in `demos/README.md`). Evaluation task 25, training seed 42. Gray dots are positions of training states. The black line is the real expert route. The colored line is the first upper-level plan, re-run offline with the planner's real settings and read out as positions by a linear read-out (held-out R2 0.978 plain, 0.983 length loss). On this task the plain plan ends 6.5 segments from the goal and the length-loss plan 1.7 segments, from a start 15.5 segments away. The task was chosen by the rule in the README (for the plain against the residual model), not by hand. The read-out is linear, so imagined states far from the data may be read out less accurately.
- Slide 3, time per search call: summary.tex, Section 6 and the appendix table "Planning Time per Search Call" (length loss 1.40 s, plain + QRL 2.90 s, plain + T2G 3.54 s; plain 2.36 s is not drawn). AntMaze, one upper-level search call.
- Slide 5, way left after one plan: summary.tex (AntMaze 83% to 11%, FourRoom 77% to 8%).
- Every chart now has a label on both axes. These labels are not counted in the word budget.
- Not added: a picture of segments of 1, 2 and 3 blocks on the frame strip of slide 1. The spacing of the five frames in `assets/antmaze_frames_strip.png` is not recorded, so brackets on it would be a made-up picture. The method diagram already shows the three lengths.
- Not found: a rollout picture or video of the plain and the length-loss models in AntMaze. The maze pictures in `cv_thu/video` show the plain and the residual models.

## DROID chart on slide 6 (added 19 Dec)

- Sources: `/scratch/js16012/tmp/bypass/droid16/t4_table.md` (plain + qrl mean 2.987; both mean 2.884; the paired contrast row) and `/scratch/js16012/tmp/bypass/stitchpos/droid_planner_table.md` (both, no head 2.884; both + QRL 2.702).
- Measure: the distance between the end of the planned actions and the end of the real actions. 16 clips, planner seeds 1 to 3, mean of training seeds 42 to 44. A lower value is better. The vertical axis starts at 0.
- Bars: plain + QRL (QRL added to the cost) 2.99 in blue; both with no learned distance 2.88 in navy; both + QRL 2.70 in navy with a blue outline. Each bar is named under it.
- The slide and the script say only that both has a lower mean.
- Caveats (in the aside, for questions): the paired difference both minus plain + QRL over three seeds is -0.10 with a 95% interval of about [-0.43, +0.23] (per seed -0.210, -0.143, +0.045), so the difference is within the noise between seeds. No success rate exists on DROID. QRL on top of both is the lowest at all three seeds (2.719, 2.585, 2.801).
- Script words that were cut to make room: "from bottom to top ... from left to right" on slide 2 (the axes are now labeled on the chart), "Normally," on slide 4, "I find that" on slide 6.

### Change to the DROID chart (19 Dec, later)

- The chart now has four bars: plain 2.99 (2.988; per training seed 3.005 / 3.163 / 2.795), plain + QRL 2.99 (2.987; 3.039 / 2.969 / 2.951), both 2.88 (2.884), both + QRL 2.70 (2.702). Sources as above: `droid16/t4_table.md` and `stitchpos/droid_planner_table.md`.
- Purpose: the first two bars show that QRL adds nothing to the plain model on real robot data. This demonstrates that relying on contrastive pairs can fail.
- Line under the chart: "On plain, QRL does not lower the end distance." It replaces the earlier line. "A lower mean" for both against plain + QRL is said in the script only.
- For questions: CRL, the other head with in-batch negatives, gives 3.07 on plain (3.065). QRL does lower the end distance on top of both (2.70, lower at all three seeds), so the claim is "can fail", not "always fails". All differences among the first three bars are within the noise between seeds. The paired contrast plain + QRL minus plain is -0.001 with [-0.443, +0.441].
- The title of the left chart is now "Against learned distances" (one word less, for the word budget).
- The title of the right chart is now "FourRoom, far goals" (one word less, for the word budget).
- Script: the DROID sentence is "On DROID robot data, QRL adds nothing to plain. Both has a lower mean." Cut to make room: "As a result," on slide 2.

## Slide 6 rebuilt (19 Dec, last pass)

- Name: the model with the length loss and the residual predictor is now "ours" on every slide face, in the script and in the asides. The word "both" is no longer used for it. Earlier sections of this file still say "both"; read it as "ours".
- One bar vocabulary on all three panels: orange = plain, blue = plain + learned distance, navy = ours, navy with blue stripes = ours + QRL. All four are in the legend row.
- Panel A, "Simulated tasks": plain + its learned distance against ours. AntMaze (QRL) 82.0 / 69.8, Cube (T2G) 44.7 / 64.0, Push-T (T2G) 48.7 / 43.3, AntMaze far (QRL) 68.7 / 28.7. Source: summary.tex, Table 1 and Section 6.
- Panel B, "FourRoom, far goals": plain 1.3, plain + QRL 87.3, ours 68.0, ours + QRL 100; QRL is the only cost (summary.tex Section 6 and Table 1; training seed 42). Moved off the slide: with QRL added to the latent cost, plain solves 45.3 and ours 62.7. The gain of QRL depends on how it enters the cost.
- Panel C, "Real robot data (DROID)": same four bars and order as panel B (2.99, 2.99, 2.88, 2.70). Sources as in the DROID sections above.
- The caption line under the DROID chart is removed. Its content is the third takeaway: "On robot data, QRL helps only with ours." Check: plain + QRL minus plain is -0.001 [-0.443, +0.441] (per seed +0.035, -0.194, +0.156); ours + QRL minus ours is -0.110, -0.241, -0.194 per seed (mean -0.182, lower at all three seeds).
- "Ours leads in Cube and trails in AntMaze" is shown by panel A and said in the script; it is no longer a takeaway line.
- Script cuts to stay under 3:00: "Higher is better." on slide 5 (the axis label says it); "Ours has a lower mean" is in the aside, and the spoken sentence is "QRL adds nothing to plain, but it lowers the mean of ours."

### Panel A of slide 6 with QRL only (19 Dec)

- The blue bar is plain + QRL (added to the cost) in every group. Values, tasks solved (%), mean of planner seeds 42 to 44:
  - AntMaze 82.0 against ours 69.8 (three training seeds; summary.tex Table 1).
  - FourRoom 100 against 100 (plain + QRL at training seed 42; ours 100 / 100 / 100 at three training seeds).
  - Cube 48.0 against 64.0 and Push-T 48.0 against 43.3 (training seed 42). Source: `report/appendix.tex`, Table "Learned Distances at Normal Goals" (`tab:distnormal`), row "Plain + QRL (Torch re-run)", and the list under it ("Cube, training seed 42: plain + QRL 48.0%"; "Push-T ... 48.0% for plain + QRL").
  - AntMaze, far goals (five cells) 68.7 against 28.7 (training seed 42; summary.tex Table 1).
- The appendix gives no interval for ours against plain + QRL in Cube (+16.0) or in Push-T (-4.7). The script therefore says only which side has more.
- Moved off the slide, the T2G comparison: Cube 64.0 against 44.7, +19.3 [+9.3, +29.3]; Push-T 43.3 against 48.7, -5.3 [-16.0, +5.3] (within the noise). T2G is no longer cited in the footer of slide 6.

### Slide 6 with the table of other learned distances (19 Dec)

- Panel A keeps two bars per group: plain + QRL added to the cost (blue) and ours (navy). In `gen_dl.py` each group of `sim` has a fourth field, plain + QRL as the only cost, which is `None` now. When a value is filled in, a third bar (light blue, `BLU2`), narrower bars and a legend chip "plain + QRL as the only cost" appear with no other change. Today that mode exists only for the far goals of FourRoom (87.3; panel B).
- The legend chip stays "plain + QRL". It was not renamed to "(added to the cost)" because the blue bar of panel B is QRL as the only cost. The mode is in each chart's horizontal axis label.
- Table "Other learned distances": tasks solved (%), from Table 1 of summary.tex, rounded to whole numbers. AntMaze / AntMaze far / FourRoom far: plain + CRL 68.0 / 40.0 / 4.7; plain + HILP 75.1 / 65.3 / 45.3; plain + T2G 78.0 / 68.7 / 39.3; plain + QRL 82.0 / 68.7 / 45.3; ours 69.8 / 28.7 / 68.0. T2G replaces the latent cost; the other heads are added to it.
- The table's 45 for plain + QRL at the far goals of FourRoom is the added mode. Panel B shows 87 for QRL as the only cost.
- The three takeaways are now one row of three bold sentences under the charts.
- Footer cites CRL, QRL, HILP and T2G.

### Slide 6: the table became a bar chart (19 Dec, final layout of the day)

- The three bar charts stay: "Simulated tasks" (plain + QRL added to the cost against ours, five settings), "FourRoom, far goals" (four bars) and "Real robot data (DROID)" (four bars).
- The table "Other learned distances" is now a bar chart in the same place. Three groups (AntMaze, AntMaze far goals, FourRoom far goals), four bars each with the name under the bar: CRL, HILP, T2G (blue) and ours (navy). Values from Table 1 of summary.tex: CRL 68.0 / 40.0 / 4.7; HILP 75.1 / 65.3 / 45.3; T2G 78.0 / 68.7 / 39.3; ours 69.8 / 28.7 / 68.0. Plain + QRL is not repeated here; it is in "Simulated tasks".
- Not on the slide: T2G replaces the latent cost; CRL, QRL and HILP are added to it.
- Legend chip for blue: "plain + learned distance".
- The vertical label of the FourRoom panel is "goals solved (%), higher is better"; the panel title carries "far goals".
- A version of slide 6 built around one main chart (five settings, five bars each) was made and set aside at the author's correction. Its generator is `/scratch/js16012/tmp/gen_dl_onechart_version.py`. The Cube and Push-T values for all four heads (CRL 27.3 / 30.0, HILP 46.7 / 52.7, T2G 44.7 / 48.7, QRL 48.0 / 48.0; appendix table `tab:distnormal`, training seed 42) are recorded there.

### Story pass on slide 6 (19 Dec)

- Story: plain fails when the goal is far; two remedies (a learned distance with a second model and negative samples, or a change of the world model); in the mazes ours recovers much of the gain with no second model and QRL stays ahead; the two remedies add up at the far goals of FourRoom (87 / 68 / 100) and on DROID (2.99 / 2.99 / 2.88 / 2.70); ours is ahead in Cube.
- "Simulated tasks" now has the plain bar (orange) first in every group. Values, tasks solved (%), mean of planner seeds 42 to 44: AntMaze 35.1 (three training seeds, as the QRL and ours bars beside it; summary.tex Table 1); FourRoom 67.3, Cube 44.7, Push-T 37.3, far goals in AntMaze 8.7 (training seed 42; `/scratch/js16012/tmp/bypass/stitchpos/FULL_matrix.md`, rows "plain, no head"; FourRoom and the far goals also in summary.tex Table 1; Cube and Push-T also in the appendix table `tab:distnormal`).
- Takeaways: "Plain fails when the goal is far." / "Ours recovers much of it with no second model." / "QRL and ours add up in FourRoom and DROID."
- Kept for questions (in the aside): in AntMaze at training seed 42, with QRL added to the cost, QRL on plain is ahead of QRL on ours (82 against 77; Table 1 gives 77.3 for ours + QRL).
- Prepared answer on how heads rank the time to the goal on DROID. These are RANKING results, not planning results. DROID, anchors 33 to 128 steps from the goal, the 384-dimensional view (view l2), rank correlation with the time to the goal, mean of three head seeds (42, 43, 44): QRL 0.13 (0.127), CRL 0.14 (0.136), raw latent distance 0.31 (0.307), regression head trained on positive pairs only 0.37 (0.366). T2G 0.28 (0.279) and HILP 0.25 (0.246) are close to the raw latent. Source: `/scratch/js16012/tmp/bypass/droid16/t2_table.md`, section "view l2", table "l2, anch 33-128" (lines 193 to 203), verified 19 Dec. The earlier one-head-seed values (QRL 0.14, CRL 0.15, positive-only 0.37; `baseline_matrix_dec16.md`, section 3) are replaced.
- Element count of slide 6: 196 (limit 200). Gridlines are one path per chart to stay under it. A fourth bar per group in "Simulated tasks" would add 10 elements.

## Names: VTL and VTL + residual (19 Dec, the author's decision)

- VTL is variable-length training with the length loss: the method of this talk. Slides 3, 4 and 5 now say "VTL" where they said "length loss". "The length loss" stays where the text means the loss term itself.
- VTL + residual is VTL with the residual predictor. It replaces "ours" (and the older "both") on slide 6. Earlier sections of this file still say "ours" or "both"; read them as "VTL + residual".
- Our methods carry "(ours)" in legends and column headings: "VTL (ours)" (slide 3 heading, slide 5 legend), "VTL + residual (ours)" and "VTL + residual + QRL (ours)" (slide 6 legend). Under single bars, slide 6 uses "VTL + res." and "VTL + res. + QRL", because the full name does not fit on one line at 24 px.
- Slide 4 title: "Method: Variable-Length Training (VTL)". Slide 5 title: "Results: Plain vs VTL".
- Slide 6 takeaways: "Plain fails when the goal is far." / "VTL recovers much of it with no second model." / "QRL adds to VTL + residual in FourRoom and DROID." Checks: AntMaze plain 35, VTL 64, VTL + residual 70, plain + QRL 82; far goals in FourRoom plain + QRL 87, VTL + residual 68, VTL + residual + QRL 100; DROID 2.99 / 2.99 / 2.88 / 2.70.
- Script: VTL is defined aloud on slide 3 ("I call this variable-length training with the length loss, or VTL."). Slide 6 says "VTL with the residual predictor" once, then "VTL plus residual". Cut to stay under 3:00: "Plain, in orange, is low." on slide 6.
- Slide 6 layout: the left top chart is 790 px wide and the right top chart 860 px; the lower charts are 820 px each with one-line vertical labels ("goals solved (%)", "end distance"), and "higher is better" / "lower is better" moved to the horizontal labels. Chart height 175 px.
- The DROID ranking result is in the slide 6 aside after "Sources / if asked", marked as ranking, not planning.

## Slide 6 rebuilt: "What It Takes to Beat VTL" (19 Dec, late)

- Story: slide 5 shows the gain over plain; slide 6 shows that every method that beats VTL + residual accepts a weakness. Backups: `/scratch/js16012/tmp/gen_dl_before_beat.py`, `/scratch/js16012/tmp/script_before_beat.py`.
- Left, AntMaze (summary_before_slidestructure_dec19.tex, Table 1; training seeds 42 to 44; T2G training seed 42): plain 35.1, VTL + residual 69.8, plain + read-out 83.3 (privileged labels), plain + QRL 82.0, plain + T2G 78.0, plain + HILP 75.1. CRL 68.0 does not beat it and is not drawn.
- Middle, AntMaze far goals (5 cells), training seed 42: plain 8.7, VTL + residual 28.7, QRL 68.7, T2G 68.7, HILP 65.3, CRL 40.0 (Table 1). Heads without negatives (`stitchpos/FULL_matrix.md`, "three models x head"): stitched positives sp_exp_q50 61.3, within-episode pairs with the exponential loss (podexp) 54.0, within-episode pairs with the Huber loss (podreg) 26.7 (also `stitchpos_prediction_dec16.md` line 61). Not drawn: sp_reg_q50 45.3, podsig 4.7.
- IMPORTANT: two heads without negatives beat VTL + residual at 5 cells (61.3 and 54.0). They are drawn because the rule is "every method that beats VTL + residual". So the takeaway "Without negatives, a second model does not beat it far away" is false and was not used. The common weakness of every bar that beats VTL + residual is a second model (the read-out is a probe on privileged labels).
- Right, beyond the data (7 cells), training seed 42: plain 4.7, VTL + residual 5.3, plain + QRL 72.7 (summary text, "Goals beyond the training range"). Six cells: plain 4.7, VTL + residual 6.0, QRL 58.7. Only QRL was run there among the learned distances.
- Takeaways: "VTL beats plain without a second model." / "Every method that beats VTL adds a second model." / "Beyond the data, QRL composes and VTL does not."
- The removed charts (simulated tasks, other learned distances, FourRoom far goals, DROID) are in the slide 6 aside after "Moved off the slide", with all values.

### Slide 6: our variants are all VTL + residual (19 Dec, late; the author's request)

- The "no negatives" bars are now heads added to VTL + residual (navy outline), not to plain. Far goals (5 cells), training seed 42: within-episode pairs, exponential loss (podexp) 54.0; stitched positives (sp_exp_q50) 44.7. Source: `stitchpos/FULL_matrix.md`, table "three models x head", rows "residual + length loss" (verified).
- Moved to the notes: plain + podreg (Huber loss) 26.7 (no podreg head exists on VTL + residual); plain + stitched 61.3 and plain + podexp 54.0; VTL + residual + QRL 56.7 (it did not fit as a ninth bar without the names under the bars running together).
- Beyond the data (7 cells): VTL + residual + stitched head 18.7 (training seed 42; FULL_matrix.md, "AntMaze 7 cells", FULL row, 22/18/16). Pending: VTL + residual + QRL at 7 cells, VTL + residual + exp.-loss head at 6 and 7 cells.
- Legend: plain; VTL + residual (ours); + head, no negatives (navy outline); learned distance (blue); read-out (gray). Brackets: "negatives + 2nd model", "privileged labels", "2nd model".
- Takeaways checked against the new bars: every bar above VTL + residual adds a second model (QRL, T2G, HILP, CRL, the read-out probe, and the two heads without negatives); at 7 cells QRL solves 72.7 and VTL + residual 5.3 (with the stitched head 18.7).
- Backups before this change: `/scratch/js16012/tmp/gen_dl_before_vtlres.py`, `/scratch/js16012/tmp/script_before_vtlres.py`.

### Final pass (20 Dec)

- Removed from the deck, the asides and this file: every mention of the AntMaze ranking test with added input dimensions (the author's request). The DROID ranking note stays in the slide 6 aside only.
- Beyond the data (7 cells), training seed 42, mean of planner seeds 42 to 44: VTL + residual + QRL 48.7 (54/44/48; `stitchpos/logs/br_vr_qrl_d7_27264721.out`), VTL + residual + exponential-loss head 22.0 (22/18/26; `br_vr_podexp_d7_27264727.out`), both verified from the RESULT lines. On the slide as the striped bar "+ QRL" (under "negatives + 2nd model") and the outline bar "pairs" (under "2nd model", next to "stitch" 18.7).
- Six cells (notes only): plain + QRL 58.7, VTL + residual + QRL 48.0, VTL + residual + stitched head 32.7, VTL + residual + exponential-loss head 31.3, VTL + residual 6.0, plain 4.7.
- Slide 6 now fills the page: charts 400 px high with ticks every 25, takeaways in one row of three at 32 px. Legend: plain; VTL + residual (ours); + QRL (striped); + positives-only head (navy outline); learned distance; read-out. The heads on VTL + residual are named "pairs" (within one episode, exponential loss) and "stitch" (stitched positives).
- The third takeaway holds: QRL composes on plain (72.7) and on VTL + residual (48.7); VTL + residual alone solves 5.3.
- Backups before this pass: `/scratch/js16012/tmp/gen_dl_before_final.py`, `script_before_final.py`, `script_notes_before_final.md`.

### Clarity pass (20 Dec)

- Slide 1: the rows are named "upper level" and "lower level"; the planning panel is "Planning at the upper level"; a key line defines the symbols (h, s: states; u: macro-action; a: real action). The script defines a macro-action (a short run of real actions) and the latent distance (distance between the model's states).
- Slide 3 script: negative samples are "pairs of states that it pushes apart". The search-time clause was cut for time (the chart shows it).
- Slide 5 is a success slide only: tasks solved (wide), way left after one plan, the two FourRoom maps. The two causal tests (position read-out; length 2 only) moved to the slide 5 notes; the summary shows them in their own figure. Answer line: "Not yet: the distance stays flat; VTL learns how long moves last." Duration: a linear probe reads the number of blocks a move lasts from the start state and the macro-action, test accuracy 0.997 to 0.999 with VTL, 0.33 to 0.47 without the loss or for plain, chance 0.33 (`/scratch/js16012/tmp/bypass/reldist/results_ts43_44.md`, table M1).
- Slide 6 is a 2 x 2 grid (AntMaze; far goals, 5 cells away; beyond the data, 7 cells away; DROID) with a right column for the key and the takeaways. Names under the bars read without the key ("stitched pairs", "1-episode pairs", "VTL + res. + QRL"). Key: "VTL + residual (ours)", "+ head, no negatives". The chips "plain", "VTL + res. + QRL", "learned distance" and "read-out" were dropped because every bar is named under it and the face is limited to 48 words.
- DROID panel: plain 2.99 (2.988), plain + QRL 2.99 (2.987), VTL + residual 2.88 (2.884), VTL + residual + QRL 2.70 (2.702); end distance, lower is better, mean of three training seeds (`droid16/t4_table.md`, `stitchpos/droid_planner_table.md`). VTL + residual minus plain + QRL: -0.10 [-0.43, +0.23], within the noise. Not drawn: VTL + residual + stitched head 2.793 and + Huber-loss head 2.829 (also lower than 2.884, within the noise, each a second model).
- Open question (slide 6 notes and the last spoken sentence): are the contrastive negatives of QRL robust to high-dimensional real-world data? AntMaze with 1152 added Gaussian dimensions (plain, training seed 42): QRL at far goals 66.0 (66/58/74) against 68.7 clean; stitched-positives head 42.0 (46/44/36) against 61.3 clean; normal goals 80.7 for both (`stitchpos/logs/sp_t1ev_*_272477*.out`, RESULT lines). On DROID, QRL gives plain no gain (2.99 and 2.99) and ranks the time to the goal worse than the raw latent distance (0.13 against 0.31; `droid16/t2_table.md`). This replaces the earlier rule "do not mention the noise test" at the author's later request (notes only, not on the face).
- Backups: `/scratch/js16012/tmp/gen_dl_before_clarity.py`, `script_before_clarity.py`, `script_notes_before_clarity.md`.

- 21 Dec, seven slides, to match the summary. New slide 6, "VTLR: VTL with the Residual Predictor": the top chart shows plain / VTL / residual / VTLR at AntMaze normal goals (42.0 / 51.3 / 51.3 / 72.7), AntMaze far goals, 5 cells (8.7 / 4.7 / 5.3 / 28.7) and FourRoom far goals, 3 doors (1.3 / 0.7 / 24.0 / 68.0), training seed 42, mean of planner seeds 42 to 44. The second chart shows plain / VTLR / plain + QRL in AntMaze (35.1 / 69.8 / 82.0, three training seeds), FourRoom (67.3 / 100 / 100), Push-T (37.3 / 43.3 / 48.0), Scene (49.3 / 46.7 / 44.7) and Cube (44.7 / 64.0 / 48.0), training seed 42. If asked why the residual: the plain predictor of the upper level preserves 11% of a change that is outside the data in AntMaze, and the residual predictor preserves 81% (CV project). The word "flat" is replaced by "plateau" on slides 2 and 5. Slide 7 takeaways: "VTL reduces the problem without a second model.", "Every method that solves more tasks than VTLR adds a second model.", "Beyond the data, a learned distance is required."

- 21 Dec, later: slide 6 links the residual predictor to the question of distance. New line under the title: "On the plateau, a changed move must still change the end of the plan. Change preserved (AntMaze): plain 11%, residual 81%." The two shares are from my CV project (the upper-level predictor of plain preserves 11% of a change that moves a state off the training data in AntMaze; the residual predictor preserves 81%). The goal distance itself is not changed by the residual predictor: its curve differs from that of plain by at most 0.013 of the plateau (`results/diag/goaldist_ant.json`, `goaldist_fourroom.json`, arm `l2o_fact_fixed2_resid`, training seed 42). The cause of the interaction with VTL was not tested. Spoken sentences cut for time: "Whether negative samples are robust to real data remains an open question." and ", and QRL solves the most tasks".

- 21 Dec, title change: the title is now "Going the Distance: Remedying Near-Sightedness in World Models". The title is no longer a question, so the answer line of slide 5 reads "The plateau remains, and VTL learns the duration of a move." without "Not yet."
- 21 Dec, six slides: slides 4 and 5 are combined into "Method and Results: VTL" (the two mazes only), slide 5 holds only the chart of the four models, slide 6 holds plain / VTLR / plain + QRL in five environments, the goals seven cells away and three takeaways. The script has 356 spoken words (2:54).

### The author's own script (21 Dec, late)

- `NOTES` in `script.py` now holds the author's hand-written script word for word. "Next slide, please." and "Thank you." are dropped. 432 spoken words: 3:29 at 130 words per minute, 3:03 at 150. The text was not cut.
- Slide 2 keeps its three builds. The opening state has no spoken text (paragraph 1 is a bracketed stage direction, which `count_spoken.py` does not count); the plateau band and the first plan are clicks 1 and 2.
- Slide 1: the label "waypoint" is now "subgoal". The panel title "Planning at the upper level" is now "Planning: model predictive control" (the script says model predictive control at each level). The two aria labels follow. Gradient descent is in the aria label only, not on the face.
- Slide 2: no change on the face. The numbers on the charts stay; the script speaks none of them.
- Slide 3: the line under "Learned distance" was "needs negative samples" and is now "negative samples, new biases". The line under "VTL (ours)" was "no negative samples" and is now "fewer assumptions". The concern about scale with noisier or more complex data is spoken only. The chart of the time per search call stays; the script does not speak of it.
- Slide 4: the answer line was "The plateau remains, and VTL learns the duration of a move." and is now "The plateau remains. Moves of varied length carry the gain." The face does not say that longer strides alone are the cause: the ablation removed lengths 1 and 3 together (VTL restricted to its length-2 moves, FourRoom 91 to 71). The duration probe (0.997 to 0.999) is no longer spoken and stays in the notes.
- Slide 5: no change on the face. The line "Change preserved: plain 11%, residual 81%." stays and is no longer spoken.
- Slide 6: bullet 1 was "VTLR reduces the problem without a second model." and is now "VTLR reduces the effect of the plateau without a second model." (the plateau itself is unchanged in the data). Bullet 2 is unchanged. Bullet 3 was "Beyond the data, a learned distance is required." and is now "Closer to real robot data, VTLR is ahead of QRL." (the strip: Scene +2.0, Cube +16.0; DROID +0.10 is within the noise between seeds).
- Backups before this change: `gen_dl_before_user_script.py`, `script_before_user_script.py`.
