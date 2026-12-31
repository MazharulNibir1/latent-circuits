# Sources for every number on the page

Paths are relative to the repository root. "A" = extensions/A_mechanism/results, "B" = extensions/B_robustness/results.

## Reproduction
- Tile 20 / 24 (3 partly, 1 not), scorecard verdicts and "here" values -> results/claims.csv (status and ours columns)
- Tile 16 / 24 -> results/latent.json: n_included, n_trained
- Tile 0.88 and row r = 0.881 -> results/latent.json: conj_r_mean
- Tile 0.91, row 0.912 / 0.993 -> results/claims.csv C0 (planted_wrec_corr, planted_subspace_overlap)
- Task r2 0.76 / 0.886 -> results/latent.json: task_r2_mean, task_r2_included_mean
- "all eight signs right in 4 of 16" -> results/latent.json: frac_motif_all_eight (0.25 of 16)
- Published values (0.93, 97.9%, 0.96, 0.89, 0.98, 4.3) -> results/claims.csv paper column
- Chart "inferred circuit matches the real weights" -> results/latent.json: conj_r_mean, conj_r_sd, control_*_mean, control_*_p95
- Chart "perturbations" -> results/latent.json: ctx_rnn_effect_median, ctx_random_control_p95, ctx_within_subspace_control_p95, sens_rnn_effect_median, sens_random_control_p05, sens_within_subspace_control_p05; note text -> results/diagnostics.json: C8_C9_specificity
- Scorecard row "decoder axis and circuit axis" (0.85 / 0.18, 0.14 / 0.41) and strip C10, C11 -> results/latent.json: suppression_latent_median, suppression_decoder_median, stim_latent_median, stim_decoder_median
- Caveat, shortcut networks r2 0.47 to 0.53 -> results/diagnostics.json: C1_failed_networks.excluded
- Caveat, printed noise 0 of 24 -> results/latent.json: variants.paper.n_included
- Caveat, 72% shrinkage, r2 0.962 against 0.961, correlations 0.66 to 0.78 -> results/planted_refit.json: truth_start.slope, no_decay.r2_all and corr_all, true_circuit_r2
- Limits, leak 28% and 91% -> results/latent.json: leak_out_of_subspace, leak_random_subspace
- Shuffled controls failed the task -> results/latent.json: shuffle_task_accuracy_mean; results/diagnostics.json: C12_matched_shuffles

## Extension A
- H1a, H1b verdicts, 0 of 20 and 1 of 20, AUC 0.03 / 0.99 -> A/summary.json: E1.H1a, E1.H1b, E1.<family>.reports_suppression.k
- Noise ceiling about 0.91 -> A/posthoc.json: early.ceil_rerun, late.ceil_rerun (exploratory)
- Chart A1 (ratios with intervals) -> A/summary.json: E1.early and E1.late ratio_circuit, ratio_decoder, ratio_true, ratio_proj; hybrid from A/summary_with_optional.json: E1.hybrid
- Motif 20 of 20, agreement 0.985 -> A/summary.json: E1.<family>.motif_c5, E1.late.agree
- Hybrid 5 of 20 -> A/summary_with_optional.json: E1.hybrid.reports_suppression.k
- H2a, H2b verdicts, gain 0.055 [0.022, 0.089] -> A/summary.json: E2.H2a, E2.H2b
- Chart A2 and text (recovery, baseline, agreement, fit r2 by angle) -> A/summary.json: E2.A_N50_<angle>.recovery, recovery_average_circuit, agree, r2
- 200 neurons at 90 degrees, 0.49 [0.38, 0.57] -> A/summary_with_optional.json: E2.A_N200_90.recovery

## Extension B
- H1a: 0.985, 0.717, drop 0.268 [0.217, 0.332], r2 0.866 and 0.894, p -> B/summary.json: e1.M200_reps25_noise0.0, e1.M25_reps25_noise0.0 (agree, r2), H1a.agreement_drop, p_holm.H1a
- H1b: 59.5%, 50.4%, about 97%, p; width and error ratios in the caveat -> B/summary.json: H1b.M25, H1b.M50 (cover_seed, cover_jack, width_*, ratio_jack), p_holm.H1b
- Chart B1 tab 1 -> B/summary_with_extended.json: e1.M<n>_reps5_noise1.0 agree, agree_others, r2_clean
- Chart B1 tab 2, planned bars -> B/summary.json: H1b; 100-start bars (42.7% [35.9, 49.5], 37.0% [28.1, 46.6]) are NOT in any summary file: recomputed for this page from B/e1s100_M25_*.pt and B/e1s100_M50_*.pt with analyse.coverage() and analyse.ci()
- Text 0.73 against 0.68, signs 98%, 0.88 to 0.90 -> B/summary_with_extended.json: e1.M25_reps5_noise1.0 (agree, agree_others, key_signs); e1.M50_* agree
- H2: gain, loss, p; caveats (0.800, 0.671, 0.892, slope 0.38 [0.33, 0.46]) -> B/summary.json: H2.*, p_holm.H2, e2.P.M25.agree and agree_raw, e2.R.M25.agree_raw
- Chart B2 tab 1 -> B/summary_with_extended.json: e2.P, e2.R0, e2.R agree
- Chart B2 tab 2 -> B/summary.json: H2.gain_M25, loss_all_neurons, rescaling_alone_M25, free_vs_penalty_M25
- 0.728 against 0.760 -> B/summary.json: e1.M25_reps5_noise1.0.agree, e2.R.M25.agree

## Layout notes (second version of the page)
- Strip of 24 dots: id, verdict and values -> results/claims.csv (status, ours, paper columns); C12 keeps its claims.csv status with the weak-evidence note from results/diagnostics.json: C12_matched_shuffles
- Stats 20 / 24, 16 / 24, 0.88 -> as the tiles listed under Reproduction
- Architecture diagram: unit names -> src/unify/latent.py (NODES); signed edges -> src/unify/exp_latent.py (INHIBIT, EXCITE); 6 inputs, 2 outputs, 75 steps of 40 ms, cue 1.2 / 0.2 -> src/unify/task.py; N = 50, n = 8, 100 starts, best 10, 24 networks -> configs latent json (rnn.N, fit.n, n_inits, n_best, rnn.n_nets); 40 E + 10 I -> src/unify/rnn.py (Ne = 0.8 N); mean inhibition -0.50 and excitation +0.59 -> results/latent.json: inhibition_mean, excitation_mean; r = 0.881 -> conj_r_mean
- Chart A1 now shows three series (fitted circuit, true sensory neurons, data on circuit axes); chart A2 three series (recovery, fit r2, agreement); the decoder chart and the second toy chart were removed
- Hero scene: toy model computed in the browser (two-unit linear circuit, mutual inhibition 3, embedded in three neurons by J = Q A Q^T); not project data

## Try it
- Toy model computed in the browser; not project data. Equations follow src/unify/linear_latent.py (J = Q A Q^T).
