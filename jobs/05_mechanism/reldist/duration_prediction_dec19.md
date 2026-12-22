# Does knowing the duration of a move help? (filed 19 Dec, before any result of these tests)

Origin: the author's request of 19 Dec. Known when written: at AntMaze, training seed 42, the duration of a move is read
from (start state, latent action) at 0.998 with the length loss, 0.336 without it (varied lengths, no loss), 0.372 for
plain. I have not seen the stored extra "prediction error over true move", nor any result at seeds 43 and 44.

Models: plain, no loss (varied lengths, head weight 0), length loss. AntMaze and FourRoom. Training seeds 43 and 44
(all three models exist in both environments); seed 42 in AntMaze as well. Validation segments only.

## D1. Without the loss, the model does not know the duration
Measure: accuracy of a linear probe for the duration from (z_t, u), and from u alone. Already filed as M1.
Prediction: no loss within 0.10 of chance (0.333) in both environments at both seeds; length loss at least 0.80.

## D2. Knowing the duration goes with a more accurate forward model
Measure: one-step error of the upper level, ||P(z_t, u, l) - z_{t+l}||^2 divided by ||z_{t+l} - z_t||^2, on held-out
segments, per true duration l = 1, 2, 3, with the true duration given as input.
Prediction: the length loss has a lower error than no loss, averaged over the three durations, by at least 5% relative,
in both environments at both seeds.
Intervention D2b (length-loss model only): shuffle the duration input alone (give 1 for 3 and 3 for 1), with the latent action unchanged.
Prediction: the error rises by at least 10% relative. This shows that the predictor uses the duration.
The same swap in the no-loss model is reported next to it without a prediction.

## D3. Knowing the duration is tied to choosing farther moves
(a) Separation in the stored set: the size of the predicted move ||P(z_t, u, 2) - z_t|| (planning-time length input 2)
for latent actions that were encoded from segments of duration 1, 2 and 3. Measure: ratio of the mean size at duration 3
to the mean size at duration 1. Prediction: the ratio is larger with the length loss than without it, by at least 0.15,
in both environments at both seeds.
(b) What the planner picks: in the existing planner logs of real tasks (results/diag/ambition_l2, or the plan dumps
that the way-left measure used), apply the trained length head to the latent actions of the first plan that the planner
picks. Measure: the share of picked latent actions that the head reads as duration 3, against the share of duration 3
in the stored set (one third). Prediction: the share is above 0.45 in AntMaze and in FourRoom. If no log holds the
picked latent actions, (b) is reported as not measurable and no new planner run is made without the author's approval.

## Rule
"Knowing the duration helps" has two possible routes. Forward-model route: SUPPORTED if D2 holds in both environments at
both seeds. Farther-moves route: SUPPORTED if D3a holds in both environments at both seeds and D3b holds where it can be
measured. Either route alone is reported as that route only. D1 is a precondition; if D1 fails, neither route is claimed.
All of this is correlational except D2b and the existing intervention of the summary (stored set restricted to
duration 2), which is quoted, not re-run.
My forecast: D1 holds. D3a holds (about 0.7). D2 is uncertain (about 0.4). D3b about 0.5.
