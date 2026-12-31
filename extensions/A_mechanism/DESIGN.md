# Extension 1-A (mechanism): when does a low-dimensional description identify the true circuit?

Status: Phase 1 design, written 2026-12-30. **No experiment has been run and no model trained.** The only
computation so far is a CPU check of the algebra in "Checks made while designing".

## The question
Langdon, Genkin & Engel (2023) argue that a circuit mechanism, unlike a bare manifold, "generates testable predictions
for perturbation experiments, offering an objective way to identify an accurate model among plausible circuits".
They leave open "under what conditions such low-dimensional connectivity underlies the manifold structure". The companion
method paper (Langdon & Engel 2025) adds that "the fit quality alone does not guarantee that the inferred model
captures the correct mechanism".

We test this where the answer is known: build networks whose circuit we chose, run the inference, and ask
(1) is the answer right, and (2) if it is wrong, **which of the method's own checks would have warned us?**

| Rank | Experiment | One line | Drop order |
|---|---|---|---|
| 1 | E1 Forced answer | If the network does *not* use suppression, does the 8-node circuit still report it? | keep |
| 2 | E2 Mixed selectivity | Does a planted circuit survive being spread over mixed-selective neurons? | keep |
| 3 | E3 Invisible twins | Which perturbations separate networks with the same task activity? | **drop first** |

E1 and E2 meet the two-experiment minimum. Extension B owns noise level, partial observation, hyperparameters and method
improvements. Here those stay fixed at the reproduction's values and all neurons are observed.

## Two facts the design rests on
Notation: tau dy/dt = -y + [W y + W_in u]_+, with [.]_+ the ReLU. The latent circuit is x with weights w, and y ~ Qx, Q'Q = I.

**Fact 1. Mixing changes the nonlinearity.** Let W = Q w Q' and W_in = Q w_in. Then x = Q'y obeys exactly
`dx/dt = -x + G_Q(w x + w_in u)`, where `G_Q(v) = Q'[Q v]_+`. The reduced system is closed and has the planted weights w, but
its nonlinearity is G_Q, not the elementwise ReLU the latent circuit model assumes.
- G_Q(v) = [v]_+ for every v if Q is non-negative with at most one non-zero per row, i.e. each neuron belongs to one node.
- The exact embedding y = Qx needs [Qv]_+ = Q[v]_+. For this to hold for every v, that form of Q is also necessary. Proof: for one row
  q we need [q.v]_+ = q.[v]_+. Taking v = e_i rules out q_i < 0. If q_i, q_j > 0, then v = e_i - t e_j gives
  [q_i - t q_j]_+ = q_i, false for t > 0. The equality can still hold on a restricted set of v.
- If Q has random symmetric entries and N is large, G_Q(v) -> v/2, because [a]_+ = (a + |a|)/2 and the |a| part averages out.
  The same w then acts as a *linear* circuit.
The method paper itself says its connectivity relation needs an open-set assumption that is "likely not fully satisfied".

**Fact 2. Some connectivity is invisible to activity.** If S contains every state visited, W and W + M(I - P_S) give identical
noiseless trajectories for any M and any nonlinearity. When Q spans S, Q'WQ is identical too. This null space is known (see prior work).

## Prior work
What we read is stated, because some full texts were blocked.

| Work | What it already shows | What that leaves us |
|---|---|---|
| Langdon & Engel 2025, [PMC11893458](https://pmc.ncbi.nlm.nih.gov/articles/PMC11893458/) (key passages) | Suppression in all clusters of 200 trained RNNs; best fits agree (r = 0.98); swapping circuits between clusters worsens the fit; fits survive a Softplus mismatch; their RNNs also show a selection vector, read as a local linear view of suppression | We found no test there on networks *built* not to suppress, or with a circuit planted in the connectivity |
| Pagan et al. 2025, [Nature 639:421](https://pmc.ncbi.nlm.nih.gov/articles/PMC11903320/) (abstract) | Three dynamical solutions to context-dependent decisions; individual rats mix them | Motivates E1: non-suppression solutions are a live hypothesis |
| Zhang, Feng & Min 2025, [eLife 103636](https://elifesciences.org/articles/103636) (abstract, reviews) | Input vs selection-vector modulation in low-rank RNNs; classical dynamics analysis cannot separate them | Does latent circuit inference separate them? |
| Zhang et al. 2026, gmLDS, [bioRxiv](https://www.biorxiv.org/content/10.64898/2026.03.12.711252v1) (abstract only) | **Closest to E1 and E2.** Well-fitted low-rank RNNs can give misleading circuits; a related NeurIPS 2026 abstract attributes this to a wrong activation function | We test the latent circuit model and its own checks; in E2 the mismatch comes from mixing, with the activation function correct |
| Qian et al. 2024, [NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2024/file/7caf9d251b546bc78078b35b4a6f3b7e-Paper-Conference.pdf) (abstract, intro, discussion) | Partial observation creates spurious attractors; calls for perturbation tests | We keep full observation |
| [arXiv 2603.26506](https://arxiv.org/html/2603.26506) (first part) | Identifiability of low-rank RNN connectivity; the null space of Fact 2 | E3 asks which tests expose it |
| Biswas & Fitzgerald 2022, [PMC10456994](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10456994/) (abstract) | Full solution space of threshold-linear networks for given responses | Same point as Fact 2, at steady state |
| Dubreuil et al. 2022, [Nat Neurosci](https://www.doi.org/10.1038/s41593-022-01088-4) (abstract) | Flexible input-output tasks need multiple populations | Predicts the loss of task ability in E2 |
| Krause et al. 2022, [NeurIPS](https://papers.nips.cc/paper_files/paper/2022/file/6cdd4ce9330025967dd1ed0bed3010f5-Paper-Conference.pdf); Hawes & Nolan 2026, [arXiv 2609.35207](https://arxiv.org/abs/2609.35207) (abstracts) | Low-dimensional activity coexists with functionally relevant high-dimensional weights | Context for E2 and E3 |

We found no prior work in our search that tests latent circuit inference on networks built to solve the task *without*
suppression, or that varies mixed selectivity over a planted circuit. The search was short; this is not a novelty claim.

## Shared protocol
- Task, noise rule ("code"), fitting settings, 100 starts and top-10 selection come from the reproduction config, unchanged.
- **The unit of analysis is the planted network, never the fit or the trial.** Seeds set both the circuit and the embedding.
- Three independent trial sets: fit, selection (choose the best start), test (final numbers only).
- Planted circuits must reach >= 0.90 accuracy. We train up to 2x the target number, take the first that pass in seed order, and
  report the pass rate.
- Report medians, all individual networks, and 95% bootstrap intervals over networks; Wilson intervals for proportions.
  One primary endpoint per hypothesis; everything else is labelled secondary or exploratory.
- "High confidence" = test r2 >= 0.93 and agreement among the top 10 fits >= 0.93. These cut-offs, and 0.80 for "circuit not recovered",
  reuse the reproduction's thresholds in configs/targets.json.

---
## E1. Forced answer: is suppression found because it is there?
**Question.** The 8-node model has sensory and choice nodes but none in between. If the true network leaves irrelevant sensory
signals intact and gates them one step later, does the inference still report context nodes inhibiting sensory nodes?

**Why it matters.** Whether prefrontal cortex suppresses irrelevant evidence is disputed. The method finds suppression where regression
methods do not. That is stronger evidence if the method can also say "no suppression".

**Method.** One 12-node template: 2 context, 4 sensory, 4 relay, 2 choice; sensory -> relay -> choice.
- *Early* (suppression is true): context inhibits sensory nodes; context -> relay fixed at 0.
- *Late* (suppression is false): context inhibits relay nodes; context -> sensory fixed at 0. No feedback onto sensory nodes.
- *Hybrid*: both allowed. Secondary; tests whether the inferred amount tracks the true amount.

Train the free weights on the task, 20 passing circuits per family. Embed each in an N = 60 RNN with one node per neuron and random positive
loadings. By Fact 1 this embedding is exact, so missing relay nodes are the only mismatch. Fit the standard 8-node model.

**Ground-truth check, before fitting.** True suppression ratio = sensory-node response to motion when irrelevant / when relevant.
Require < 0.3 for Early and > 0.8 for Late.

**Hypotheses**
- **H1a (false alarm).** In Late networks the fit is good (r2 >= 0.93) *and* shows the suppression motif (reproduction claim C5) in at least half.
  *Refuted* if at most 10% do so. In between is inconclusive.
- **H1b (which check warns us).** The method's perturbation test flags Late networks better than fit quality does. Remove the inferred
  context -> sensory edges in the circuit, apply Q dw Q' to the RNN, and take |predicted - actual| behavioural change. Endpoint: AUC (Late vs Early)
  of this error minus AUC of (1 - r2). *Refuted* if the difference is <= 0; supported only if its 95% interval excludes 0.

I do not know which way H1a will go. The late-gated signal may simply not fit, which would be good news for the method.

**Baselines and controls.** Early networks (method should succeed). Regression decoder axis, as in claim C10. Random same-size
rank-one perturbations. A 12-node fit with the true masks, to show the data are fittable; it is a positive control, not a proposed method.
**Secondary.** Inferred vs true suppression ratio across all families; whether q_sensory lands on true sensory or on relay neurons.
**Statistics.** Wilson interval for H1a; paired bootstrap over networks for H1b; Cliff's delta for family differences.
**Compute.** 60 networks x 100 starts = 6,000 fits, 3x the reproduction's main fit (20 x 100), plus the 12-node control. Convert to time from its logged `seconds_fit`.
**Main risk.** Late circuits may not train, or may cheat through sensory-sensory weights. The ground-truth check catches this; if fewer than
12 of 40 pass, report that and stop.
**If null** (no false alarms): the method can reject its favourite answer. This strengthens the published suppression claim.

---
## E2. Mixed selectivity: does a planted circuit survive distribution over neurons?
**Question.** As neurons move from serving one node to serving many, does inference still return the planted w, and do the usual checks notice if not?

**Why it matters.** Mixed selectivity is the reason latent circuits were proposed. Fact 1 says mixing alone changes the effective nonlinearity,
even when the model's activation function is correct. The reproduction's control C0 plants *activity* (y = Qx + noise),
which assumes this problem away. We plant *connectivity* in a running RNN.

**Method.** Q(theta) = nearest orthonormal matrix to cos(theta) Q_clustered + sin(theta) Q_random, with theta = 0, 22.5, 45, 67.5, 90 degrees, N = 50, 8 nodes.
- *Arm A, primary:* fix Q(theta) and train w through the exact reduced system, so each network does the task and w is known.
- *Arm B:* take the w trained at theta = 0 and only change Q. Same weights, different embedding; behaviour may fail, and that is reported.

10 circuits per angle per arm. Run each as a full N-neuron RNN with W = Q w Q', then fit as usual.

**Hypotheses**
- **H2a (silent failure).** At one or more angles, the median network passes "high confidence" while corr(w_hat, w) < 0.80.
  *Refuted* if recovery is >= 0.80 at every angle where confidence is high. Endpoint: arm A, medians over 10 networks.
- **H2b (cause).** Refitting with the true G_Q in place of the ReLU raises recovery by at least 0.10 (paired median) at the worst high-confidence angle,
  or at 45 degrees if there is none. *Refuted* if the gain is < 0.05. This fit is given the answer's nonlinearity: a causal control, not a usable method.

**Baselines and controls.** theta = 0 (should recover). Neuron-permuted W and random Q for the connectivity check. Predicting w from the average planted circuit, so
that a shared motif cannot pass as recovery. One N = 200 run at 90 degrees, where Fact 1 predicts a more linear circuit.
**Secondary.** Overlap of three subspaces: top-8 activity PCs, column space of W, inferred Q. W has rank <= 8, but rectification pushes activity out
of its column space, so activity- and connectivity-based subspaces should separate as theta grows. Also corr(Q_hat' W Q_hat, w_hat), the paper's check: does it fall with recovery?
**Statistics.** Bootstrap intervals per angle; Spearman trend over angles; paired Wilcoxon for H2b.
**Compute.** 5 angles x 2 arms x 10 networks x 100 starts = 10,000 fits (5x the main fit), plus 1,000 for N = 200 and 1,000 for H2b. If time is short, cut arm B to 3 angles.
**Main risk.** At high mixing the circuit is nearly linear and may be unable to do the task. Then arm A has no networks there; we report the
angle at which training fails and use arm B for recovery.
**If null:** the elementwise-ReLU assumption is safer than the algebra suggests, and we can state up to what mixing.

---
## E3. Invisible twins: which perturbation separates them? (drop first)
**Question.** Two RNNs with matching task activity but different connectivity: do the review's validation tests separate them, or are off-manifold pushes needed?

**What is guaranteed, and so is not a finding.** By Fact 2 the twins match in noiseless activity and in Q'WQ. The open part is the response to perturbations, which move the state off the
visited set, and to the network's own noise, which does so for free.

**Method.** Take 10 trained reproduction RNNs. S = the smallest top-k activity PCs that keep twin trajectories at r2 >= 0.999 over all 72 conditions.
Twin = W + D(I - P_S), scaled to 0.3 of ||W||. D is (i) random or (ii) a hidden channel from a direction outside S to the right-choice axis.
Tests, all with equal perturbation size and trial number: inferred-edge removal (Q dw Q'), pushes along Q, random pushes off S, single-neuron silencing, and no perturbation.
Endpoint: d' between original and twin in P(choose right).

**Hypotheses**
- **H3a.** Median d' for within-Q tests is at most half that for random off-S pushes. *Refuted* if the ratio is >= 1.
- **H3b.** Latent circuits fitted to a twin differ from the original's no more than two refits of the original do (difference in correlation < 0.05). *Refuted* otherwise.

**Controls.** Original vs itself with new noise (sets the d' floor); same-size weight change *inside* S (should be visible to all tests).
**Exploratory.** Whether trial-to-trial residual covariance alone separates the twins, at the default noise only.
**Statistics.** Paired over the 10 RNNs; bootstrap interval on the d' ratio.
**Compute.** Simulation only for H3a; 3,000 fits for H3b (original, twin, refit).
**Main risk.** With N = 50 and rectification, activity may fill nearly all dimensions. Go/no-go: k <= 40. If it fails, train 10 RNNs at N = 200. Twins also break Dale's law, so they are not biologically matched.
**If null** (within-Q tests separate twins well): the published validation is stronger than Fact 2 suggests.
**Why it ranks last.** Its core is known algebra and its closest prior work is the strongest.

---
## Ideas rejected
- *Line attractor vs feedforward chain:* already done by Qian et al. 2024.
- *Symmetric vs asymmetric ring attractors:* easy degeneracy, but no link to latent circuit inference, the review's central proposal.
- *Optimal perturbation design:* active literature ([Wagenmaker et al. 2024](https://arxiv.org/abs/2412.02529)), and closer to extension B's enhancement role.
- *New fitting method that adds relay nodes or learns G_Q:* extension B's territory. E1 and E2 could motivate it.

## Checks made while designing (CPU, no training, no fitting)
- Reduced system of Fact 1 matches the full RNN to 5e-15 or better at N = 50 and 400, at all five angles.
- Relative squared distance of G_Q from the ReLU, N = 50, one random draw: 0, 0.016, 0.118, 0.320, 0.537 across the five angles. At 90 degrees the
  distance from v/2 is 0.124 for N = 50 and 0.015 for N = 400.
- A hand-built 12-node Late circuit matches the hand-built 8-node suppression circuit in accuracy at default noise (about 0.70 each), while its
  sensory motion response is unsuppressed (irrelevant/relevant slope 0.625/0.623, against 0.000/0.622). So the two mechanisms can be built; both need training to reach 0.90.

These numbers informed the design. They are not results.

## Before Phase 2
1. The reproduction must pass its checks, including C0, since E1 and E2 reuse `latent.fit`.
2. Possible reproduction problem: `exp_latent.planted_circuit` scored 0.73-0.74 on CPU for seeds 5, 6 and 7 using the test's own formula, but
   `test_planted_circuit_solves_task_by_suppression` requires > 0.9. Likely cause: the choice nodes' difference mode has recurrent gain 0.7 + 0.9 = 1.6, so
   noise is amplified into a choice before the stimulus.
3. `latent.expand` ties the last two nodes to the outputs, so the 12-node control needs a local version in this folder.

## Run version, fixed 2026-12-30 before any network was planted or fitted
The user chose E1 and E2; E3 is not run. All GPU work must end by 21:00 UTC.

| | Core (this is the reduced version; it decides every hypothesis) | Optional (secondary; runs only if a slot is free) |
|---|---|---|
| E1 | Early 20 and Late 20 networks, 100 starts each; 12-node control on 10 networks per family, 30 starts | Hybrid 20 networks |
| E2 | Arm A at all 5 angles; arm B at 45 and 90 degrees (0 is shared with arm A); H2b refit, 100 starts, 10 networks | Arm B at 22.5 and 67.5; N = 200 at 90 degrees, 30 starts |
| Fits | 4,600 + 8,000 = 12,600 | 2,000 + 2,300 = 4,300 |

H1a, H1b, H2a and H2b use core jobs only, so whether an optional job finishes cannot change a verdict.
If time runs out, unfinished parts are reported as "incomplete". Sample sizes are not adjusted after looking at results.

### Clarifications made at the same time, also before data
1. **H1a needs a real effect, not just a sign.** Claim C5 asks only that four weights average below zero, which tiny weights can meet by chance.
   A network now counts as "reports suppression" if r2 >= 0.93, C5 holds, *and* the fitted circuit's own irrelevant/relevant sensory
   response ratio is below 0.5 (the C10 cut-off). The C5-only share is also reported.
2. **H1b** error = mean over the 72 context x motion x colour conditions of |predicted - actual change in P(choose right)|. It is only meaningful if H1a is not refuted.
3. **"Agreement"** = mean correlation of the best fit's weights with the other nine of the top ten.
4. **H2a** uses angles with at least 5 passing networks. If no angle reaches high confidence, the verdict is "untestable", not "supported".
5. **Planting.** Start from the reproduction's hand-built circuit with 30% weight jitter; 3,000 Adam steps on the reproduction's task and loss through the full RNN.
   Input and output weights of planted circuits are fixed at 1. In E1, cross-feature sensory links are not allowed.
6. **E1 embedding** is exact without noise. Noise enters each neuron, so with noise on it is approximate.
7. Weight-permutation control in E2 shuffles all neurons; planted networks have no excitatory/inhibitory classes to preserve.
8. The predict-from-the-average control uses the other networks at the same angle.

### Correction to the design-stage checks
The "about 0.70 accuracy" for hand-built circuits came from an older version of the reproduction's planted circuit. With the current one, the 8-node suppression
circuit scores 0.976 and the 12-node Late circuit 0.956 on the same CPU check. Late circuits are still unsuppressed (irrelevant/relevant 0.625/0.623). Item 2 of
"Before Phase 2" is resolved: 0.977-0.987 on seeds 5-7.

## Interpretation plan, added 2026-12-30 03:30 UTC
Written after the smoke job, before any extension network was planted or fitted. **No criterion, threshold or job changed.** It responds to a finding in the
checked reproduction (its README and results/planted_refit.json, one planted circuit): without weight decay, fits explain activity as well as the true circuit
(r2 0.962 vs 0.961) while those equally good fits have weights that correlate with the truth at only 0.66 to 0.78 (corrected: an earlier note said -0.07 to 0.78, but the -0.07 fit was a poor one, r2 0.88). With weight decay, weights shrink to about 72% and fits
started at the truth drift to the same wrong answer.

**So two failures must be kept apart**
- *Weights not determined:* several weight matrices explain the data equally well and weight decay picks one. The mechanism may still be right.
- *Wrong mechanism:* the fitted circuit suppresses irrelevant evidence when the network does not, or predicts the wrong effect of a perturbation.

| Measure | Rests on | Affected by undetermined or shrunken weights? |
|---|---|---|
| Fit r2; true, projected and decoder suppression ratios | activity | no (projected ratio depends on Q) |
| Circuit's own suppression ratio (H1a) | the circuit's behaviour | little; it is a ratio of responses |
| C5 motif (H1a) | average signs | partly, when the weights are small |
| Perturbation error (H1b) | effect *size* | **yes**; shrinkage can create error even for a correct mechanism |
| Recovery corr(w_hat, w) (H2a, H2b); corr(Q'WQ, w_hat) | exact weights | **yes, directly** (correlation ignores uniform shrinkage only) |
| Agreement of the top 10 | exact weights | shows that the *objective* prefers one answer, not that it is right |

**Consequences for the fixed verdicts**
- H2a can come out "supported" at 0 degrees, where nothing is mixed. That would show undetermined weights, **not** harm from mixed selectivity. Any claim about
  mixing must rest on the change relative to 0 degrees.
- H2b's gain has the same limit: a small gain does not clear the nonlinearity if the weights were never determined.
- H1a is the measure best able to show a wrong mechanism. H1b is reported with the caveat above.

**Added checks, all EXPLORATORY; they cannot change a verdict**
1. r2 of the *true* circuit (w, Q) under the latent model, next to the fitted r2. Similar: weights not determined. Truth clearly worse: the model class cannot express the network.
2. E2 on visited states: does Q_hat w_hat Q_hat' y match Q w Q' y? This ignores weight differences the data never test.
3. E2 signs: share of strong true weights (|w| above the network's median) whose sign is recovered.
4. E1 perturbations by direction: correlation of predicted and actual change over the 72 conditions, which ignores effect size.
5. E1 relabelling: if Late networks look suppressed in the projected activity too, check whether the "sensory" axes load on relay neurons.

## Changes after seeing data
**2026-12-30 16:20 UTC. The r2 >= 0.93 cut-off was a design error.** It was copied from the reproduction without computing the noise ceiling of these networks. A rerun of the true
network with fresh noise scores only 0.906 (Early), 0.908 (Late) and 0.871-0.904 (E2 angles) on the same scale. The positive control therefore failed (1/20 Early), H1a's "refuted" does not
show that the method rejects Late networks, and H2a could not be tested. **Verdicts are unchanged and stay on record:** H1a refuted, H1b refuted, H2a untestable, H2b inconclusive.
H1b also rested on effect size, as the interpretation plan warned.

Added after seeing results, all exploratory: `posthoc.py`, `results/posthoc.json`, two figures. The five checks planned at 03:30 were done; new ones are the noise ceilings, dose and true-edge
perturbations, the circuit-versus-data gap, node matching, accuracy and within-angle tests, and the same checks on the reproduction's 16 trained RNNs. The fitted input weights had not been saved, so they were re-estimated
(6 numbers per circuit); median r2 then matches the saved value to within 0.01.

### Confirmatory rerun, described only, NOT queued
- **New networks** from unused seeds: 20 Early and 20 Late for E1, 10 per angle for E2.
- **Cut-off:** fit r2 (noise-averaged model) divided by the r2 of condition averages from other trials, at least 0.95. This needs no ground truth. The value is chosen from today's data, so it must be tested on new networks.
- **Positive control gate:** at least 16 of 20 Early networks must pass, or the test is declared invalid, not refuted.
- **H1a':** at least half of Late networks pass the cut-off and show suppression. *Expected to be refuted:* today 0 of 20 Late and 20 of 20 Early reach 0.95.
- **H1c (new, main):** a circuit-versus-data gap above 0.1 flags at least 80% of Late and at most 10% of Early networks. *Refuted* otherwise.
- **H2a':** as H2a with the new cut-off. *Expected to be borderline:* 0, 22.5 and 45 degrees would qualify today, with lowest recovery 0.801 against the 0.80 limit.
- **H1b':** score the perturbation test by direction of effect, with a dose series, not by size at one dose.
- Save all fitted parameters.
