# Paper results package

Generated from the repository's committed Phase 9 binary experiment outputs.

## Suggested placement
- Table 1: experimental configuration in the Experimental Setup section.
- Table 2: independent-test performance for the two paired attack scenarios.
- Table 3: category-wise attack recall; discuss severe minority-category weaknesses.
- Table 4: target alerts/exclusions and honest-client false exclusions.
- Table 5: round-wise validation and aggregation trajectory (full data in CSV).
- Table 6 and Figure 2: confusion-matrix counts and matrices.
- Figures 1, 3, 4, 5 and 6: performance, class-wise recall, training trajectory, detector timeline and accepted clients.
- Figure 7: test-set ROC and precision-recall curves. It is generated after the evaluator has been rerun to save continuous attack probabilities.

## Interpretation cautions
- Client 7/seed 57 and client 5/seed 58 are separate paired scenarios; do not pool them as repeated-seed averages.
- For client 5/seed 58, the calibrated target was not excluded in any of 7 active attack rounds; two honest client-round exclusions occurred.
- For client 7/seed 57, the calibrated target was excluded in 6 of 7 active attack rounds after the two-consecutive-alert rule; no honest exclusions were recorded in that run.
- The seed-58 all-honest holdout had 2 false-excluded client-rounds out of 100 (2.0%), both for client 3.
- CCTRT should not be described as improving classifier accuracy. Report the measured paired differences and detection trade-offs.
- The binary test split was not used in binary training/calibration, but it was examined in earlier seven-class project analyses; do not call it historically unseen.
- The detector calibration is based on three clean seeds and one fixed non-IID partition. Generalization across partitions, clients and attack strategies remains limited.

All figures are saved as 300-DPI PNG and vector PDF; tables are saved as CSV and Markdown.
