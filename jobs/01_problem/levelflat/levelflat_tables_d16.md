
## AntMaze   real distance = level-1 moves (xy); planning horizon: level 1 = 4, level 2 = 18 level-1 steps; expert trip: 1.51 moves per step, start to goal 17.4 moves
| level | seeds | plateau (x random pair) | r90 real | r90 own steps | still rising (top/mid) | rho near (<4) | rho far (>10) | C at L1 range / plateau | C at L2 range / plateau | own range / r90 | 1 L2-step before goal: latent left | real left |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| L1 | 1 | 1.09 | 3.2 | 3.2 | 0.94 | 0.94 | 0.00 | 1.06 | 0.99 | 1.9 (range 6.0) | 0.82 | 0.20 |
| L2 | 3 | 1.08 [1.06, 1.09] | 3.9 [3.9, 4.0] | 2.0 [1.9, 2.0] | 0.98 [0.98, 0.99] | 0.85 [0.71, 0.91] | 0.03 [0.02, 0.03] | 1.03 [1.03, 1.04] | 0.99 [0.98, 0.99] | 4.5 [4.4, 4.5] (range 17.4) | 0.71 [0.70, 0.71] | 0.20 [0.20, 0.20] |
| L2 authors (3-level model) | 1 | 1.10 | 4.3 | 2.2 | 1.02 | 0.92 | 0.07 | 0.99 | 0.97 | 1.4 (range 6.0) | 0.80 | 0.13 |
| L3 (3-level model) | 2 | 1.05 [1.04, 1.05] | 5.9 [5.7, 6.1] | 1.5 [1.4, 1.5] | 1.11 [1.09, 1.12] | 0.84 [0.84, 0.85] | 0.13 [0.12, 0.15] | 0.91 [0.89, 0.92] | 0.97 [0.97, 0.97] | 2.9 [2.9, 3.0] (range 17.4) | 0.80 [0.77, 0.83] | 0.13 [0.12, 0.13] |
  median net xy move of validation pairs: 2 steps = 1.6 moves, 4 steps = 1.5 moves, 8 steps = 1.5 moves, 18 steps = 1.6 moves, 24 steps = 1.7 moves, 40 steps = 3.7 moves
  L1: time-based (elapsed steps) r90 44.5, rho_time far 0.42; cross-episode xy pairs: r90 3.5, rho far 0.33
  L2: time-based (elapsed steps) r90 46.0 [45.9, 46.1], rho_time far 0.44 [0.43, 0.44]; cross-episode xy pairs: r90 20.7 [4.6, 28.7], rho far 0.37 [0.35, 0.38]
  L2 authors (3-level model): time-based (elapsed steps) r90 46.9, rho_time far 0.44; cross-episode xy pairs: r90 29.8, rho far 0.40
  L3 (3-level model): time-based (elapsed steps) r90 48.6 [48.3, 48.8], rho_time far 0.45 [0.45, 0.46]; cross-episode xy pairs: r90 30.7 [30.7, 30.7], rho far 0.47 [0.46, 0.47]

## FourRoom   real distance = level-1 moves (xy); planning horizon: level 1 = 2, level 2 = 24 level-1 steps; expert trip: 1.75 moves per step, start to goal 21.9 moves
| level | seeds | plateau (x random pair) | r90 real | r90 own steps | still rising (top/mid) | rho near (<4) | rho far (>10) | C at L1 range / plateau | C at L2 range / plateau | own range / r90 | 1 L2-step before goal: latent left | real left |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| L1 | 1 | 0.95 | 6.3 | 6.3 | 1.14 | 0.94 | 0.15 | 0.50 | 1.01 | 0.6 (range 3.5) | 0.64 | 0.16 |
| L2 | 3 | 0.97 [0.96, 0.97] | 6.1 [6.1, 6.2] | 3.1 [3.0, 3.1] | 1.12 [1.12, 1.12] | 0.95 [0.94, 0.95] | 0.21 [0.20, 0.22] | 0.55 [0.54, 0.55] | 1.02 [1.02, 1.02] | 3.6 [3.6, 3.6] (range 21.9) | 0.66 [0.65, 0.66] | 0.16 [0.16, 0.16] |
  median net xy move of validation pairs: 2 steps = 2.0 moves, 4 steps = 3.3 moves, 8 steps = 5.9 moves, 18 steps = 9.1 moves, 24 steps = 10.4 moves, 40 steps = 12.0 moves
  L1: time-based (elapsed steps) r90 12.4, rho_time far 0.14; cross-episode xy pairs: r90 3.7, rho far 0.05
  L2: time-based (elapsed steps) r90 12.2 [11.9, 12.5], rho_time far 0.14 [0.14, 0.15]; cross-episode xy pairs: r90 3.6 [3.6, 3.7], rho far 0.11 [0.10, 0.12]

## Push-T   real distance = level-1 steps (elapsed); planning horizon: level 1 = 2, level 2 = 16 level-1 steps; task length 15 steps
| level | seeds | plateau (x random pair) | r90 real | r90 own steps | still rising (top/mid) | rho near (<4) | rho far (>10) | C at L1 range / plateau | C at L2 range / plateau | own range / r90 | 1 L2-step before goal: latent left | real left |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| L1 | 1 | 0.97 | 5.9 | 5.9 | 0.97 | 0.67 | -0.10 | 0.29 | 1.03 | 0.3 (range 2.0) | 0.60 | 0.13 |
| L2 | 3 | 0.98 [0.97, 0.99] | 5.5 [5.4, 5.6] | 2.7 [2.7, 2.8] | 0.96 [0.95, 0.98] | 0.66 [0.65, 0.66] | -0.11 [-0.12, -0.09] | 0.29 [0.29, 0.30] | 1.01 [1.00, 1.02] | 2.7 [2.7, 2.8] (range 15.0) | 0.61 [0.60, 0.62] | 0.13 [0.13, 0.13] |

## Cube   real distance = level-1 steps (elapsed); planning horizon: level 1 = 2, level 2 = 4 level-1 steps; task length 4 steps
| level | seeds | plateau (x random pair) | r90 real | r90 own steps | still rising (top/mid) | rho near (<4) | rho far (>10) | C at L1 range / plateau | C at L2 range / plateau | own range / r90 | 1 L2-step before goal: latent left | real left |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| L1 | 1 | 1.02 | 21.8 | 21.8 | 1.17 | 0.49 | 0.39 | 0.28 | 0.60 | 0.1 (range 2.0) | 1.06 | 0.50 |
| L2 | 3 | 1.13 [1.13, 1.13] | 28.3 [28.2, 28.3] | 14.1 [14.1, 14.2] | 1.53 [1.51, 1.58] | 0.56 [0.55, 0.56] | 0.51 [0.51, 0.52] | 0.32 [0.31, 0.32] | 0.65 [0.64, 0.66] | 0.1 [0.1, 0.1] (range 4.0) | 1.08 [1.07, 1.09] | 0.50 [0.50, 0.50] |

## Scene   real distance = level-1 steps (elapsed); planning horizon: level 1 = 2, level 2 = 4 level-1 steps; task length 4 steps
| level | seeds | plateau (x random pair) | r90 real | r90 own steps | still rising (top/mid) | rho near (<4) | rho far (>10) | C at L1 range / plateau | C at L2 range / plateau | own range / r90 | 1 L2-step before goal: latent left | real left |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| L1 | 1 | 0.80 | 39.9 | 39.9 | 1.29 | 0.37 | 0.34 | 0.03 | 0.10 | 0.1 (range 2.0) | 0.60 | 0.50 |
| L2 | 1 | 0.81 | 39.9 | 19.9 | 1.27 | 0.36 | 0.34 | 0.03 | 0.10 | 0.1 (range 4.0) | 0.66 | 0.50 |
