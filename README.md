# Manifolds and circuits: a computational reproduction of the argument in Langdon, Genkin & Engel (2023)

**Project page:** https://MazharulNibir1.github.io/latent-circuits/ (interactive summary of the paper, the reproduction and the extension experiments).

**What this is.** The paper is a *review* (a Perspective). It contains no new model, dataset or results table, so there is
nothing to reproduce number for number. This project reproduces its **central argument** in code: a low-dimensional manifold
description and a circuit description of the same computation can be linked, and the link can be tested causally.
Wherever a number is compared, that number comes from the primary paper the review relies on for its last step
(its ref. 121, Langdon & Engel), **not** from the review.

**Status: full run finished 30 Dec 2026.** 20 of 24 pre-set criteria were met, 3 partly, 1 not. Two of the 20 (C5, C12) and the perturbation
results (C8, C9) need the caveats given under the table; please read them before quoting anything.

## The paper in plain language

Record many neurons during a task and their joint activity usually stays on a low-dimensional surface, the *neural manifold*.
Separately, circuit models explain behaviour through who connects to whom. The review argues these are two views of one thing:

1. **Head direction (review Fig 1).** Cells wired in a ring, with local excitation and broad inhibition, hold one bump of activity.
   The bump's position is the heading, and the set of possible bumps is a ring-shaped manifold. The fly's anatomy confirms this circuit.
2. **Low-rank networks (Box 3).** In cortex neurons are mixed and unordered. A connectivity matrix `m n^T` still makes the *pattern* n
   drive the *pattern* m. The circuit exists between activity patterns, not between individual cells.
3. **Latent circuits (Box 4).** Any small circuit A can be hidden in a big network as `J = Q A Q^T`. Each small connection becomes a
   rank-one pattern in the big network, so a prediction about the small circuit can be tested by perturbing the big one.
4. **Trained networks (ref. 121).** Fit a small circuit to the activity of a trained RNN, then check it against the RNN's real weights and
   by perturbing them. The review uses this to argue that a manifold found only by regression can mislead.

## Models, equations and where they live

| Step | Equation | Code |
|---|---|---|
| Ring attractor | `tau dr/dt = -r + [W r + I]+`, `W_ij = (J0 + J1 cos(th_i - th_j))/N` | `src/unify/ring.py` |
| Rotation cells | copies of the bump, gain `[1 +- beta v]+`, projecting `+-delta` around the ring | `ring.simulate_rotation` |
| Closed-form bump | `J1 f1(thc) = 1`, `A = -I0/(cos thc + J0 f0)` | `ring.bump_theory` |
| Low-rank RNN | `dx/dt = -x + (1/N) sum_l m_l n_l^T tanh(x) + I` | `src/unify/lowrank.py` |
| Mean field | `1 = cov(m,n) <1 - tanh^2(kappa z)>` | `lowrank.rank1_fixed_point` |
| Linear latent circuit | `J = Q A Q^T`, edge j to i becomes `q_i q_j^T` | `src/unify/linear_latent.py` |
| Task | 2 context cues, motion L/R, colour R/G, 2 choices, 75 steps of 40 ms | `src/unify/task.py` |
| RNN | `y' = (1-a) y + a [W_rec y + W_in u + noise]+`, 40 E + 10 I units | `src/unify/rnn.py` |
| Latent circuit | the same dynamics with 8 nodes, `y ~ Q x`, Q orthonormal through the Cayley transform | `src/unify/latent.py` |
| Link to the RNN | `Q^T W_rec Q ~ w_rec`; perturbation `dW = Q dw Q^T` | `latent.conjugate`, `latent.perturbation` |

Experiments are `src/unify/exp_*.py`, settings are `configs/*.json`, and figures use only the saved results (`src/unify/plotting.py`).

**Why the last step is not circular.** The fit sees the RNN's inputs, activity and outputs, never its weights. That
`Q^T W_rec Q` then resembles `w_rec` is therefore a real test. Its controls are random subspaces, permuted neurons (within E and I) and
permuted node labels. Two further checks: a hand-planted circuit must be recovered (C0), and fits to trial-shuffled activity must be
less consistent (C12).

## How to run

```bash
cd .
.venv/bin/python -m pytest -q            # tests, on the GPU if there is one (about 2 min)
.venv/bin/python run_all.py --smoke      # pipeline check, writes to smoke/ (numbers are NOT results)
.venv/bin/python run_all.py              # full run, writes to results/ and figures/
.venv/bin/python run_all.py --only ring lowrank linear
.venv/bin/python run_all.py --only latent --variant code    # one noise variant; `paper` is the other
.venv/bin/python run_all.py --merge      # combine saved parts, redraw figures, rescore claims.csv
.venv/bin/python run_all.py --fresh      # ignore saved results and checkpoints
.venv/bin/python experiments/diagnostics.py      # exploratory checks from saved weights (CPU, about 2 min)
.venv/bin/python experiments/planted_refit.py    # exploratory refits of the planted circuit (GPU)
```

Finished parts are skipped and interrupted training resumes from `results/checkpoints/` (saved every 25 epochs), as long as the
config is unchanged. After changing *code*, use `--fresh`. At full size one variant needs about 18.5 GB of GPU memory and 1.7 GB of RAM.

To rebuild the environment: `python -m venv --system-site-packages .venv && .venv/bin/pip install pytest`
(uses the installed torch 2.9.1, numpy, scipy, matplotlib).

Seeds are fixed in the configs. Network i is initialised from `seed + i`. GPU arithmetic is not guaranteed bit-identical between runs.

## Results

Claims, sources and pass criteria were fixed in `configs/targets.json` before any experiment ran (hash in `configs/targets.lock`), and scoring is
automatic (`results/claims.csv`). The numeric thresholds are ours. "Paper" numbers are from Langdon & Engel (2025), never from the review.
Later checks that explain these results are in `results/diagnostics.json` and `results/planted_refit.json`; they are exploratory and changed no status.

### Steps 1-3: hand-built models (the review gives no numbers)

| | Claim | Ours | Status |
|---|---|---|---|
| R1 | Bump persists without input | drift 0.012 deg over 100 tau; amplitude within 0.07% of closed form | reproduced |
| R2 | Only one bump survives | 32 of 32 trials | reproduced |
| R3 | Ring manifold without ring layout | closed ordered loop, also with scrambled neurons; gone with shuffled weights | reproduced |
| R4 | Rotation cells integrate velocity | held-out r2 0.9997 (rms error 7.6 deg after travelling hundreds of degrees); landmark error 0.05 deg | reproduced |
| R5 | Narrower wiring, higher linear dimension | rank 7 to 23, PCs 6 to 15, always one closed ring | reproduced |
| L1 | Rank one confines activity to a plane | residual 7e-16; random matrix 3% (equal norm), 52% (equal spectral radius) | **partial** |
| L2 | n drives m | error 2e-7; orthogonal input drives nothing | reproduced |
| L3 | Low-rank decisions, even hidden in random weights | 98.0%, 97.9% with random weights, 49% without the structure | reproduced |
| L4 | Two rank-one terms make a ring | radius within 1.4% of mean field | reproduced |
| B1, B2 | Linear latent circuit and its perturbations | exact to 3e-14 | reproduced |

- **L1** is partial because the equal-norm control leaks 3%, under our 10% bar. That control turned out weak; the matched-radius one leaks 52%.
  Confinement holds for the input currents x. The firing rates tanh(x) are a curved image of the plane (48% of their norm lies outside it).
- **L4:** the ring is approximate. In a finite random network the states creep along it (21 deg rms), so it is not a perfect memory.
- **L3:** the hidden rank-one part is only 1.8% of the squared weight norm, yet decides the behaviour.

### Step 4: latent circuits in trained RNNs

24 RNNs were trained. **C2-C12 use only the 16 that learned the task** (r2 at least 0.8 and accuracy at least 0.9, fixed in advance). Conclusions apply to
RNNs that solve the task.

| | Claim | Paper | Ours | Status |
|---|---|---|---|---|
| C0 | Recover a circuit we planted (our control) | - | weights r = 0.912, subspace overlap 0.993 | **partial** |
| C1 | RNNs learn the task (r2) | 0.93 +/- 0.01 (200 RNNs) | 0.76 +/- 0.18 (all 24); 0.886 (the 16) | **not reproduced** |
| C2 | Variance in 8 PCs | 97.9% (one RNN) | 98.4% | reproduced |
| C3 | Circuit fit, held-out r2 | 0.96 (one RNN) | 0.927 +/- 0.013 | **partial** |
| C4 | Q^T W_rec Q matches w_rec | r = 0.89 (one RNN) | 0.881 +/- 0.040; controls -0.00, 0.16, 0.13 | reproduced |
| C5 | Context inhibits irrelevant inputs; inputs excite their choice | all clusters | 16/16 on average; all eight signs right in 4/16 | reproduced, see below |
| C6 | Ten best fits agree | r = 0.98 +/- 0.02 | 0.984 +/- 0.027 | reproduced |
| C7 | Between-RNN / within-RNN variance | 4.3 | 11.3 | reproduced (direction), size differs |
| C8 | Removing context inhibition lets colour leak in | one RNN, qualitative | 16/16 RNNs, median +0.24 | reproduced, see below |
| C9 | Removing red to right cuts right choices | one RNN, qualitative | 16/16 RNNs, median -0.29 | reproduced, see below |
| C10 | Irrelevant / relevant motion response | decoder about equal, circuit suppressed | decoder 0.85, circuit 0.18 | reproduced |
| C11 | Stimulation shifts choices | circuit axis yes, decoder axis little | +0.41 against +0.14 | reproduced |
| C12 | Activity constrains the circuit beyond the task | significant | p < 1e-30 in 16/16 | criterion met, **weak evidence**, see below |

**C1: why the mean is 0.76.** The networks fall into two groups. Sixteen learned the task (r2 0.82-0.94). Eight did not (0.47-0.53, accuracy about 72%). Those eight all
found the same shortcut: add motion and colour and ignore the cue. Their choices follow the relevant and irrelevant feature equally (0.46 and 0.45) and barely
change with context, and a perfect "ignore the cue" adder would score 75%. The median (0.87) sits in the good group, so it hides them. Even the good 16 average
0.886, below the paper's 0.93. The paper says its RNNs were trained "to the same level" of performance, and the official tutorial warns that not every run succeeds; neither says
how many failed. C2-C12 therefore say nothing about networks that fail.

**C3.** Our score is on single noisy trials. The RNN itself, rerun with fresh noise, predicts its own activity at only r2 = 0.931 (0.942 without noise). Our fit
(0.927) is essentially at that ceiling. Against noise-free activity it reaches 0.954.

**C5.** Every input-to-choice weight is right in all 16 RNNs. The context weights are right on average, but usually only one of each pair is strongly
inhibitory; individual signs are right in 50-94% of RNNs. The paper reports such lopsided circuits as two of its three clusters.

**C8, C9: how specific are the perturbations?** Against random rank-one changes of the same size, the effect is clear (above the 95th percentile in 16/16 and 15/16 RNNs).
Against random changes *inside the fitted 8-dimensional subspace* it is not: the patterned change is typically at the 88th percentile, and above the 95th in only 6/16 and 5/16.
So the data support "this subspace matters, and the predicted direction of effect is right", not "only this connection could do it".
The paper does not report this comparison in its main text.

**C12.** In the paper the shuffled-response circuits still do the task well. Ours do not (median accuracy 69%; 0.1% of them reach 90%). They may
differ because they failed the task, not because activity adds information. We met our written criterion but do not count this as a real replication.

**C0: how far to trust the inferred weights.** We hid a known 8-node circuit in 50 units and asked the method to find it.
- *Found:* the right subspace (0.993), the sign of every real connection, near-perfect relative sizes among them (r = 0.991), and the behaviour (r = 0.996).
- *Not found:* exact weights. All are shrunk, to about 72% of the truth, and connections that are truly zero come out at about 0.23 rms.
- *Why:* the search is not failing. All 100 starts agree, and fits started *at the true circuit* move away to the same wrong answer (r = 0.917).
  Activity alone does not pin the weights down. With weight decay switched off, fits explain activity as well as the true circuit does
  (r2 0.962 against 0.961), but the three that fit that well have weights that correlate with the truth at only 0.66 to 0.78. (Two fits only about 0.012 lower in r2 correlate at 0.28 and 0.30; the worst fit, r2 0.88, at -0.07.) Weight decay picks one answer, the one with small weights.
- *What this means for the rest:* subspace, signs of strong connections and direction of perturbation effects are credible. Exact weights, weak
  connections and effect sizes are not (the recovered circuit predicted a context effect of 0.76; the true one is 0.49). **C6 needs care:** ten fits agreeing shows
  the objective has one preferred answer, not that the answer is right. C4 is the stronger evidence, because it compares with weights the fit never saw.
  This was tested on one planted circuit, so how far it carries over to trained RNNs is an inference.

## Deviations, assumptions and discrepancies

**A discrepancy between the primary paper and its released code.** Eq. 24 puts recurrent noise `sqrt(2/a) sigma = 0.474` inside the ReLU;
the code uses `sqrt(2a) sigma = 0.095`, five times less. We run both. The code's version was designated primary in advance, on the
assumption that the published numbers came from the code. That assumption is not verified.

**What happened with the printed noise level.** With the Eq. 24 noise, none of our 24 RNNs passed the inclusion test after 500 epochs, so claims
C2-C12 are "not testable" for that variant (`results/claims_paper_noise.csv`; C0 weights r = 0.77, C1 r2 = 0.39). The scoring is not to blame: tested with *no* noise, those networks still reach only about 72%
accuracy (median). Networks trained at the code's noise level also fail when tested at the printed level (16 of 24 usable drops to 0). This
fits the published results having used the code's noise, but does not prove it: a different training length or learning rate might work.

| Choice | Primary paper text | Released code | Here |
|---|---|---|---|
| Cue level | 1.2 on, 0.2 off | 1.2 added to the 0.2 baseline (1.4) | text |
| Initial weight spread | variance 1/N | s.d. 1/N | code (the text's value would give many units mixed signs) |
| When errors count | cue period and last 750 ms | last 750 ms | text |
| Latent `w_rec` start | uniform, s.d. 1/n | normal, s.d. 0.025 | text |
| Loss terms | sums | means | code (the penalty weights only make sense with means) |
| Stopping a latent fit | patience of 25 epochs | fixed 500 epochs in the tutorial | fixed 500 epochs |
| RNN training length | not given | 150 epochs in the tutorial | 500 epochs |
| Ensemble | 200 RNNs, 100 fits each | - | 24 RNNs trained, up to 20 analysed, 100 fits each |
| Permutation test | 500 fits, one RNN | - | 100 fits for every analysed RNN |
| Perturbation size | not given | - | full removal of the connection, plus a dose curve |
| Stimulation size | not given | - | 0.2 as an input current, plus a sweep |

- RNNs are analysed only if output r2 is at least 0.8 and accuracy at least 0.9 (16 of 24). C1 is reported over **all** trained RNNs.
- The best of 100 fits is selected on one set of trials and scored on another.
- Ring and low-rank parameters, and the exact forms of those two models, are **ours**. The review describes them in words only.
- Numeric pass thresholds are ours; neither paper states any.

**Changed after the first smoke test, before any full run** (settings of our toy models; the criteria were not touched):
ring widths now start at kappa = 1 (at 0.5 excitation outweighs inhibition and activity diverges); the decision network has less input
noise and a smaller overlap (before, even an ideal observer scored below the 0.95 criterion); the two-bump cues are narrower (some
had started merged); planted-circuit gains were re-picked by task accuracy. For L1 the equal-norm random control turned out weak and
misses our 0.1 threshold. We kept that criterion and added a second control with matched spectral radius beside it.

## Limitations

- This is a reproduction of concepts from a review. The monkey PFC analysis of ref. 121 is not attempted, nor are grid cells or fly data.
- The trained-RNN evidence shows the link exists in *these* networks. The review itself says it is unknown whether brains work this way.
- A good match in a trained RNN is partly favoured by the setup: 8 nodes for 6 inputs and 2 outputs, near-orthogonal inputs, and one input per node.
- Several circuits can explain the same activity (see C0). The inferred circuit is the small-weight one the regulariser prefers.
- About 28% of what `W_rec` does to the subspace leaks out of it (91% for a random subspace), so it is not perfectly closed.
- The connectivity relation `Q^T W_rec Q = w_rec` is exact only if the fit is perfect and the same units are active; otherwise it is approximate.

## Possible extensions (not built)

1. **When does the link break?** Vary the latent size and the RNN's rank, and add units unrelated to the task. The review names this as the open question
   ("under what conditions ... low-dimensional connectivity underlies the manifold").
2. **Same manifold, different circuits.** Build RNNs with matching activity but different mechanisms and test whether inference tells them apart.
3. **Partial recording.** Fit from only a fraction of the units and measure when perturbation predictions fail. This is the case experiments face.

## Sources

- Langdon, Genkin & Engel (2023), *Nat Rev Neurosci* 24:363-377, doi:10.1038/s41583-023-00693-x. Author manuscript read in full: https://pmc.ncbi.nlm.nih.gov/articles/PMC11058347/ (text only; figures were read through their captions).
- Langdon & Engel (2025), *Nat Neurosci* 28:665-675, doi:10.1038/s41593-025-01869-7, open access: https://pmc.ncbi.nlm.nih.gov/articles/PMC11893458/ . Source of all numbers and of the RNN and latent-circuit methods. Its supplementary figures were not consulted.
- Official code, https://github.com/engellab/latentcircuit (MIT, Copyright (c) 2024 Engel Lab). Read as a reference for unstated settings. Not copied or executed; everything here is a separate implementation.


## Licence

Code is released under the MIT licence (see `LICENSE`). The papers are not included; see the links above.
