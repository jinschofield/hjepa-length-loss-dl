# Length-loss mechanism in Push-T and Cube: prediction (filed Dec 9, before results)

Diagnostic: diag_lenmech_k.py (copy of h_jepa/diag_lenmech.py; KT pusht 8, cube 2), 3 seeds per model.
Models: {env}_l2o_fixed2{,_ts43,_ts44} vs {env}_l2o_rand_uni{,_ts43,_ts44}.

Account under test (from AntMaze and FourRoom): with the length loss the stored latent actions are near full size
(step_queue_mean), found plans make bigger moves (found_step), and imagined arrival is higher (arrive).

Success: Cube plain 43% vs length loss 50% (helps). Push-T 39% vs 37% (no help).

Expectation:
1. Cube: rand_uni > fixed2 in step_queue_mean, found_step and arrive, in the seed means and in most seed pairs.
2. Push-T: a smaller difference than Cube, or none, on the same three fields.
3. If Push-T shows the same pattern as large as Cube, the account is not sufficient: the pattern then appears without a success gain.
