# External multi-sensor structure analysis: protocol

Written and committed before either data set was downloaded on this machine and before any statistic below was
computed. Nothing in this file is changed after the computation; amendments, if any, are appended with a date and
a reason, and results before and after an amendment are both kept.

## Question

Does the whole-report structure studied in the manuscript (Proposition 3, Theorem 3, Proposition 8) appear in
real multi-sensor evidence outside a testbed built to have it? The sources and their readings are real; the
duplication is imposed by the model class and is not observed. Every risk below is the exact minimax or exact
worst-case risk on an empirical law, not a simulation of copies.

## Data

1. UCI Condition Monitoring of Hydraulic Systems (archive.ics.uci.edu/dataset/447). 2,205 cycles of 60 s. Sources: the 17
   channels PS1-PS6, EPS1, FS1, FS2, TS1-TS4, VS1, CE, CP, SE (M = 17). Labels from profile.txt.
2. UCI Gas Sensor Array Drift (archive.ics.uci.edu/dataset/224), batches 1-10. 13,910 measurements of six gases. Sources: the 16
   sensors (M = 16). Features per sensor in file order: dR, |dR| normalised, EMAi(0.001), EMAi(0.01), EMAi(0.1),
   EMAd(0.001), EMAd(0.01), EMAd(0.1).

## Episodes, splits and statistical units

- Hydraulic: one cycle is one episode. Cycles in file order are cut into 10 contiguous blocks of near-equal size;
  blocks 1, 3, 5, 7, 9 are training and blocks 2, 4, 6, 8, 10 are test. Unit for spread: the test block.
- Gas: one measurement is one episode. Batches 1-5 are training, batches 6-10 are test (the drift is real and
  makes this a temporal shift). Unit for spread: the test batch.

## Report types (K = 2), thresholds from the training partition only, task-agnostic

- Hydraulic, per channel: type L fires if the cycle mean lies outside the 10th-90th percentile range of training
  cycle means of that channel; type V fires if the cycle standard deviation exceeds the 90th percentile of the
  training cycle standard deviations of that channel.
- Gas, per sensor: type S fires if |dR| exceeds the 80th percentile of the training |dR| of that sensor; type T
  fires if |EMAi(0.1)| exceeds the 80th percentile of the training |EMAi(0.1)| of that sensor.

A source whose two types are both silent sends no report. The state of an episode is
n = (n01, n10, n11): the numbers of sources with pattern (0,1), (1,0), (1,1), type order (L, V) and (S, T).

## Tasks (all fixed here; every eligible task is reported)

- Hydraulic (4): cooler (100 vs 3 or 20; y = 1 degraded), valve (100 vs below 100), pump leakage (0 vs 1 or 2),
  accumulator (130 bar vs below 130).
- Gas (15): every pair of gases i < j, restricted to their measurements; y = 1 for gas j.

Eligible: at least 30 episodes of each class in the training partition and in the test partition.

## Statistics per eligible task (cap D = 2 as in the main experiment; exact, on the test law unless stated)

- E1 (structure): H1 = R_B(P) - R*(whole, unrestricted). Present if H1 > 0.005.
- E2 (coordinate-wise conservatism): J2 = R*(coord, D=2) - R*(whole, D=2). Present if J2 > 0.005.
- E3 (fitted rules): the whole-report minimax rule fitted on the training law (D = 2) against the count baselines
  fitted on the training observations without copies: logistic on log counts, logistic on clipped counts, smoothed
  count table, order rule (smoothed table on sign(A1 - A2) and coordinate presence), and a logistic on log counts
  trained on whole-report copies drawn uniformly from {1, 2, 3} per original (five draws per training episode).
  Statistic: minimum over these baselines of the exact label-aware worst case (D = 2) on the test law minus that of
  the fitted minimax rule. Met if > 0.005.
- E4 (pattern presence): the exact label-aware worst case of the fitted minimax rule minus the test Brier score of
  the pattern-presence rule fitted on training data (copy-invariant). Met if > 0.005.
- E5 (descriptive): G2 = R*(whole, D=2) - R*(whole, unrestricted); the label-blind minimax value at D = 2.

Spread: each statistic is also computed on every test unit separately; the minimum and maximum are reported.
No p-values; the tasks are not treated as independent replications.

## Dataset-level reading (fixed here)

For each data set: the structure is called present if the median H1 over eligible tasks exceeds 0.005, absent
otherwise. E2-E4 are summarised as the number of eligible tasks meeting them. A data set with no eligible task is
reported as such.

## What is not claimed

Natural duplication is not observed in either data set. A positive H1 says that the evidence of real sensors
has the whole-report structure the theory exploits; it says nothing about how often such copying occurs.

## Amendment B1 (2026-11-30, after the first task was computed)

The definition of G2 in E5 above has the sign reversed. As in the manuscript (Proposition 8), G2 is
R*(whole, unrestricted) - R*(whole, D=2) >= 0, the risk the cap D = 2 saves. Found when the first task returned a
negative value; E5 is descriptive and no other statistic or threshold is affected.
