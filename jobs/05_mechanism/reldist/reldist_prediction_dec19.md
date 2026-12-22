# Relative distance: does the length loss teach how far a move goes? (filed 19 Dec, before any result)

Origin: the author's hypothesis of 19 Dec. The length loss may not teach distance to the goal, but it may teach
relative distance, i.e. the distance of a move from its starting point.

State when written: no result of this test read. Known already: the latent goal distance between real states is
unchanged (curve within 0.032; rank correlation with true steps 0.158 plain, 0.163 length loss, 0.165 combination,
AntMaze, training seed 42).

## Measurement
Validation segments, lengths 1, 2 and 3 blocks, sampled uniformly. Models: plain (`l2o_fixed2`), no loss (varied
lengths, head weight 0), length loss (`l2o_rand_uni`). AntMaze and FourRoom. Training seed 42 first.
Inputs to each read-out: the start state z_t and the latent action u = E(a_{t:t+l}). No length input.
- M1. Elapsed blocks: accuracy of a fresh linear probe (and of a one-hidden-layer MLP probe) that predicts l from
  (z_t, u). For the length loss, also the accuracy of its own trained length head. Chance is 0.33.
- M2. Displacement: R^2 of a fresh linear probe from (z_t, u) to the real displacement of the agent over the segment
  (xy in the mazes), on held-out segments.
- M3. Latent displacement: Spearman correlation between ||P(z_t, u, 2) - z_t|| and the real displacement, over
  segments of all three lengths (planning-time length input 2).
Probes are fitted on half of the validation segments and scored on the other half, same split for all models.
Plain's action encoder has only seen length 2; its rows at lengths 1 and 3 are out of distribution and labeled so.

## Predictions
- P1. M1 linear probe: length loss at least 0.15 above no loss in both environments; length loss at least 0.80.
- P2. M2: length loss at least 0.05 above no loss in both environments.
- P3. M3: length loss at least 0.10 above no loss in both environments.
- My forecast: P1 holds (the head is trained for it). P2 and P3 are uncertain; I put each at about one half.

## Rule
"The length loss teaches relative distance (how far a move goes from its start)" is SUPPORTED if P1 holds and at
least one of P2, P3 holds in both environments. It is "length only" if P1 holds and neither P2 nor P3 does: the
latent action then encodes the count of blocks without encoding how far the agent moves. It is REFUTED if P1 fails.
One training seed is a first read; seeds 43 and 44 follow only if the first read is not "refuted".

## Amendment (19 Dec, filed after the seed-42 read, before any seed-43 or seed-44 result)
The seed-42 read cannot close the rule, because FourRoom has no no-loss model at training seed 42. Read at seed 42:
AntMaze P1 holds (0.998 against 0.336), P2 fails (+0.044), P3 fails (-0.092); FourRoom has no comparison.
So SUPPORTED is already excluded. To settle "length only" against REFUTED, I run the same script, unchanged, at
training seeds 43 and 44 in both environments, where plain, no loss and length loss all exist. The predictions and the
rule are unchanged and are applied per seed. No threshold is changed. The M2 target stays the scalar distance.
