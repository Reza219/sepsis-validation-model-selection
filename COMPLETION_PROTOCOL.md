# Bounded completion protocol (v1)

**Status: post-discovery robustness design, specified before these new runs.** This is informed by the original 40-candidate results and two referee assessments. It is not an independent preregistration, a new external cohort, or a search for a new algorithm. The manuscript remains an empirical investigation of a single public ICU benchmark. Results may weaken the current narrative; report them rather than change the grid or seeds.

## Scope and estimand

Assess the stability of the difference in held-out stay-balanced pooled AP between configurations selected by row-wise and stay-disjoint CV, over fresh stratified outer partitions and development samples of the same finite PhysioNet cohort. Retain both original fixed defaults, the one-SE heuristic, and the two secondary AP measures. A single outer split is not an independent hospital or population. Report all four sizes, not just favorable contrasts. The original full-grid experiment remains separate and unchanged.

## Frozen new design

- 15 outer splits, indices 0 through 14; outer random state `20261210 + 10000*(split+1)`. Each has a 25% holdout of stays, stratified by hospital and event status.
- Within each reservoir, draw development samples of 25, 100, 400 and 1,000 event-positive stays using the original `benchmark.draw`, seed `outer_seed+101`; controls preserve the reservoir case-control ratio and hospital composition. Nest samples within split across sizes as in v1. The new outer samples can overlap with each other and the original data; no independent-population replication is claimed. Store all assignments and audit overlap.
- Use the original preprocessing, training weights, models, temporal features, and three-fold splits. Inner row and group split seeds are `outer_seed+10` and `outer_seed+20`; model seed `outer_seed+fold`, final `outer_seed+100`. All final candidates trained on exactly the same development rows within a cell.
- Eight candidates, two in each family; all use the 110-feature temporal representation. The reduced grid intentionally retains the prior fixed defaults and endpoints of tree complexity, including configurations implicated by the original results. No current-only candidates: this limits computational cost and is a substantive restriction, not a replication of all 40 choices. Selection order matches the original.

| ID | Settings |
|---|---|
| LR_temporal_0 | C=0.05 (original fixed LR) |
| LR_temporal_4 | C=20 |
| HGB_temporal_0 | 7 leaves, minimum leaf 40 |
| HGB_temporal_3 | 31 leaves, minimum leaf 20 (original fixed HGB) |
| RF_temporal_0 | depth 3, minimum leaf 20 |
| RF_temporal_4 | unlimited depth, minimum leaf 2 |
| ET_temporal_0 | depth 3, minimum leaf 20 |
| ET_temporal_4 | unlimited depth, minimum leaf 2 |

For block-validation sensitivity, use splits 0, 3, 6, 9 and 12 at 400 and 1,000 events only. Divide each stay's chronological eligible rows into three contiguous chunks (sizes differ by at most one). Rotate fold labels per stay using a random offset from a generator seeded `outer_seed+30`. No embargo; same stay may occur in both training and validation. This changes proximity and event exposure simultaneously; it is a probe, not a causal test isolating temporal dependence, nor a valid unseen-stay deployment scheme. Keep original stay weights. Record train/validation row counts, positive hours, stay counts and positive-stay overlap by scheme and fold. Both classes must be present in all train and validation folds or the run stops explicitly; do not select another seed silently. Compare block versus row and group on the same outer fitted predictions.

Fit budget: `15*4*8*7 = 3360` base fits, plus `5*2*8*3 = 240` block CV fits, total **3600**. Additional fold-mean AP choices reuse predictions, so require no fits. One-SE computed with the original heuristic. Do not use the new test data to choose a different grid, default or threshold.

## Analysis and reporting

1. For each split/size/scheme, report candidate rankings, selections, three AP variants, empirical best-in-grid regret and exact family/configuration decomposition. Primary contrast grouped minus row; grouped minus original fixed HGB is key secondary. Report paired means, SD, ranges and win counts. Report paired changes across sizes (same split), not comparisons between separate intervals. Compare block vs row and group on the prespecified five splits. Include positive-stay exposure summaries.
2. Inspect split-level distributions and estimates of conditional Monte Carlo precision over random split/draw seeds. The reported MC intervals describe the mean across the random partition mechanism conditional on this observed finite dataset, not uncertainty about a newly sampled patient population. A conventional independent-replicate population t-test is not valid. Repeated outer splits vary both training and test records, but overlap; they do not uniquely separate test and training variance. The Nadeau-Bengio correction was proposed by the referee; its standard train/test-ratio approximation was not established for these highly subsampled, paired nonlinear AP and adaptive-selection contrasts. Do not present it as an exact confidence interval. If used as a sensitivity check, document the ratio and assumptions and label approximate. Keep the original paired stratified test bootstrap explicitly conditional.
3. Prespecified selection comparison: pooled OOF AP versus arithmetic mean of three fold AP scores (same weights). Report any changed selections and held-out performance; don't pick whichever has better test AP. Family-restricted selection and performance metrics are descriptive secondary analyses.
4. Compare the reduced grid experiment with a retrospective replay of the same eight candidates in the original 20 full grids. This helps separate the changed grid from partition effects; replay is not independent evidence. Report full and reduced grid results, not only the reduced results. The replay, performed after fixing this proposed eight-candidate grid, gives grouped-minus-row AP +0.00117/+0.00802/+0.02323/+0.02815 at the four sizes. It removes the low-count reversal. Retain the grid unchanged, explicitly acknowledge this dependence, and interpret new splits as a reduced-grid robustness check rather than an independent confirmation of the full-grid crossover.
5. Original prediction audit: recover the 25-event archive, verify all candidates and selections against raw stored predictions; verify the remaining 15 original cells on the PC using `verify_completed.py`. Audit is not a refit. The 25-event ZIP passed integrity and 23 distinct selected-candidate primary AP checks (all 25 selection records) in the current session. Full raw-data rerun from `PhysioNet2019_training.zip` into NEW directories, with original 40-grid runner and documented environment, remains the referee's reproducibility requirement; do not overwrite the original outputs. Compare counts, prepared arrays and assignments, candidate metrics and choices, noting floating-point/platform differences; preserve all predictions for public deposit subject to license and institutional requirements. A clean full rerun adds 5,600 fits, separate from the 3,600 new robustness fits. Do not begin it before evaluating the reduced-grid results. If a full independent rerun is unaffordable, disclose this and seek venue-specific advice rather than claim completion.

## Bounded decision rule

No claim of a universal sample-size threshold or clinical deployment. If large-cohort grouped advantage is robust over the new partitions, describe the benchmark-specific pattern; if not, report variability and narrow the conclusion. If the within-stay block results do not support temporal proximity as an explanation, omit mechanistic attribution. If grouped selection is not consistently better than fixed HGB, say so. Do not add another dataset, algorithm, pseudo-event correction, pilot planner, or full-pipeline bootstrap in this completion programme. A new-domain generalization claim would require a new study, outside this scope. No new fits beyond this protocol and the reproducibility rerun are authorized by this plan.
