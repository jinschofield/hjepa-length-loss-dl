# DL talk script (six slides, 21 Dec)

Six slides with builds, one numbered paragraph per click. 499 spoken words: 4:00 at 130 words per minute, 3:30 at 150 (numbers counted as spoken, 2 seconds per slide change; limit 3:00).
Slides: `slides_6slides_dec21.pdf`. Conditions and extra numbers: `deck_dec21_src/script_notes.md`.

## Slide 1: Title and set-up (0:00–0:31, 67 words)

1. A hierarchical joint embedding predictive architecture, or H-JEPA, plans with world models at two levels of abstraction.

2. **[click: upper level]** The upper level predicts at a coarser resolution than the lower level, passing subgoals down to the lower level for execution.

3. **[click: planning]** During planning, Model predictive control at each level uses gradient descent to compare action sequences based on whether their resulting predicted latent endpoints are close to the goal.

## Slide 2: Problem (0:31–1:07, 73 words)

1. [opening state: the chart of the latent distance; no spoken text]

2. **[click: the plateau of the curve]** However, in navigation environments like AntMaze, if a state is sufficiently far from the goal, we observe that the latent space begins to be unable to differentiate moderately far and very far states.

3. **[click: first plan]** This means that if we start far from the goal, model predictive control may be unable to tell whether it is making progress out of the very far region, and its optimized plans will stop very far from the goal.

## Slide 3: Motivation (1:07–1:45, 78 words)

1. An existing remedy is using a secondary specialized model that learns a distance, such as via quasimetric reinforcement learning. This method uses negative samples for contrastive learning of distance. Such architectural changes might not scale well as data increases in noisiness or complexity, increase planning time, and can introduce new inductive biases.

2. **[click: VTL]** In the pursuit of a generalizable method that makes fewer assumptions about the environment, I design a solution that changes the world model from the inside.

## Slide 4: Method and results (1:45–2:46, 129 words)

1. Standard H-JEPA trains the upper level on action segments of a fixed length. In my method, VTL, the length of action segments can vary from one to three. We also train a small classifier head to be able to predict the length from the hidden representation of the state and action.

2. **[click: results]** With VTL, for those environments where we observed the plateau problem, the initial plans now arrive much closer to the goal, and success rises significantly.

3. **[click: answer]** While the plateau in the latent space still remains, we find through ablations that it is the ability to take variable length strides, of which the majority taken are longer strides that enables these improvements. We note that longer strides are more likely to enter the pre-plateau area around the goal.

## Slide 5: VTL with the residual predictor (2:46–3:07, 40 words)

1. We also see significant success gains of using a residual predictor, that is predicting the change in state rather than the state itself, when using this method. The combination of these two architectural changes culminate in our best method, VTLR.

## Slide 6: Comparison with a learned distance (3:07–4:00, 112 words)

1. This chart compares VTLR with QRL, a learned distance that is added to plain H-JEPA. QRL solves more tasks in AntMaze and Push-T, and VTLR solves more in Cube. VTLR rivals QRL in most environments without needing negative samples or more planning time. We find that, as environments begin to resemble real robot data, VTLR even outperforms H-JEPA with QRL. We see this in DROID and OGBench Cube.

2. In summary, we find that VTLR allows for the overcoming of the symptoms of the latent goal distance plateau without the use of a specialized auxiliary model, and seems to fare better than alternatives in environments that resemble real robot data.
