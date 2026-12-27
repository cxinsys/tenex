# Interpret transfer entropy

Suppose you know the current value of gene B. Does knowing the current
value of A tell you more about the next value of B? Pairwise transfer
entropy (TE) measures this gain in predictive information, in bits.

## Read the direction

For one step of target history and a lag of `tau`, the score from A to B
is the difference between two conditional entropies.

$$
T_{A \to B}
= H(B_{t+\tau}\mid B_t)
- H(B_{t+\tau}\mid B_t,A_t)
$$

The first term measures the uncertainty that remains when you know B.
The second includes A. A larger reduction means more predictive
information from A. Reversing the roles changes the prediction problem.
The score gives neither the sign of regulation nor an effect size for
a perturbation.

In a pairwise matrix, `scores.matrix[i, j]` corresponds to source `i` and
target `j`. For a multivariate fit with selected sources, use
`scores.source_indices` to map rows back to the input variables.

## Choose a time axis

For regular observations five minutes apart, `tau=2` predicts ten minutes
ahead. For pseudotime, it predicts two **positions** ahead in the sorted
list. The elapsed biological time between positions can vary. Measurements
from nearby cells can share a cell state or follow a common trajectory
without direct regulation.

Keep independent trajectories separate. Test whether high-ranking
regulators persist across plausible roots, lags, and cell orders. A
stable hub can still have an uncertain set of individual targets.

## Distinguish a score, an edge, and a hub

Consider a transcription factor (TF) with moderate scores for 30 targets
and another with a single very high score. Ranking pairs may put the second TF first. Ranking
TFs by the number of selected outgoing edges may favor the first.

- A **score** measures dependence for one directed pair under an estimator.
- An **edge** is a pair retained by a selection rule. Optional data
  processing inequality (DPI) trimming can remove additional edges.
- A **hub** is a highly connected regulator under a specified ranking.
  Its rank depends on the source list, selection rule, and any priors.

A positive estimate can arise from finite samples. The default `FDR()`
uses a nominal threshold on standardized scores. It cannot guarantee false
discovery control for the inferred edges. Choose an [edge selection
rule](inference.md) appropriate for the assumptions you can justify.

## Choose what to measure

Use [histogram TE](compute.md) to count transitions between discrete
expression levels. [Gaussian TE](gaussian.md) fits linear relationships
between continuous variables. [Multivariate estimators](multivariate.md)
allow you to account for other regulators in longitudinal data.
