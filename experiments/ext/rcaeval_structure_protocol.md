# RCAEval: whole-report structure on independently collected telemetry — protocol (frozen before computation)

Written 29 Nov 2026 after inspecting only file formats (column names, sampling, one inject time) of one case; no
pattern, count or risk of RE2 traces has been computed before this file was committed. Exploratory, post hoc with
respect to the paper's confirmatory analyses; no hypothesis is confirmatory. All results are reported.

## Question
Does whole-report structure carry information beyond coordinate presence (H1 > 0) on telemetry that was not designed
for this theory? RCAEval has no copying with known lineage; this checks the evidence structure only, not copying.

## Data and suitability
RCAEval RE2 and RE3 (Zenodo 14504481). Suitable = per-service latency AND error time series available:
`tracets_lat.csv` and `tracets_err.csv` (15-s samples, one column per service operation). Present for RE2-OB (90
cases) and RE2-TT (90 cases). Not present for RE2-SS (no traces) and RE3 (raw traces only): excluded, not reprocessed.

## Construction
* Source = service (operation columns grouped by the service prefix before the first '_'); the trace exporter
  column (`traceservice_*`) is dropped. M = number of services in the system.
* Windows relative to the injection time t0 (as in the paper's RCAEval protocol): H [t0-600, t0-420) history,
  N [t0-360, t0-180) normal, F [t0+60, t0+240) fault.
* Per source and window: latency = mean of the non-zero latency samples of its operations; error = mean error
  sample of its operations. A source with no non-zero latency sample in the window or in H is missing (no report).
* Types: L if latency_w >= 1.5 * latency_H; E if error_w >= error_H + 0.05. Pattern (L,E); 00 is not a report.
* Thresholds fixed here; secondary grid (reported in full, not selected): L factor {1.25, 2.0}, E increment
  {0.02, 0.10}.

## Tasks (both reported)
* T1 detection: episodes = N windows (y=0) and F windows (y=1) of every case.
* T2 cause: F windows of `delay` cases (y=0) against `loss` cases (y=1).

## Quantities (exact, on the empirical law of each system and task; oracle, descriptive)
H1 = R_B(coordinate presence) - R*_whole,inf; J_D = R*_coord,D - R*_whole,D for D in {1,2,4}; G_2 and B_2
(Proposition 8); R_B(pattern presence) and R*_whole,2 on marginal counts; share of episodes with both exclusive
patterns (10 and 01) by class; class-conditional pattern shares. Stability: the same quantities with each of the
three replicates left out. No rule is tuned; nothing is selected after seeing the results.

## Reading
H1 > 0.005 in a system and task: structure beyond presence exists there. H1 ~ 0: it does not (Proposition 3(ii)
then predicts the supports do not separate by order). Either outcome is reported.

## Amendment A1 (implementation, after the first computation)
The error series contain missing samples (NaN). The first implementation averaged them with NaN propagation, so a
source with any missing error sample could never report type E. Missing error samples are now ignored (mean of the
available samples). No threshold, task, window or definition was changed. The first output is kept as
`rcaeval_structure_before_A1.csv`.
