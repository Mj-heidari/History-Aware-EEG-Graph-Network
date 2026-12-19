Pre-change EEG and within-person reaction time
=============================================

Healthy Brain Network | Contrast Change Detection | R4, R5, R7

This study estimates how much trial-aligned EEG adds to recent behavior
when forecasting response time at contrast change. Each release serves
once as the evaluation cohort. Participants are disjoint within each fold.

Study design
------------
The behavioral reference combines cross-fitted boosted trees with a
residual network. Eight EEG encoders share the behavioral forecast.
The proposed model combines multiscale temporal filters, four-head
electrode attention, a gated temporal recurrence and masked spectral
pretraining. Its EEG input covers the 2.5 seconds preceding a change.

Results
-------
Across 712 participants and 38,624 responses, participant-averaged
absolute error was 262.45 ms for behavior, 261.78 ms for the pretrained
graph and 261.66 ms for the temporal convolutional network. The graph
reduced error by 0.668 ms relative to behavior (95% participant bootstrap
interval 0.394 to 0.955 ms). These exploratory comparisons do not
establish an advantage for graph attention over simpler EEG models.

The trial-alignment analysis compares current and preceding windows
with the same behavioral inputs. On 11,718 pairs with foreperiods within
50 ms, aligned EEG reduced error by 0.619 ms (0.210 to 1.023 ms).

Repository
----------
run.py and settings.py define the experiment and data location (HBN_ROOT).
events.py, raw_data.py and history.py construct trial inputs and targets.
baseline.py, models.py and train.py implement the predictors.
metrics.py, diagnostics.py and figures.py summarize evaluation outputs.
check.py and smoke.py cover model checks and synthetic BDF integration.
analysis/ contains the aggregate verification and figure generation code.
results/ contains summary statistics. Negative error differences favor
the first predictor. In effects.csv and matched_duration.csv this is
graph_ssl. Classification contrasts report differences in AUROC or AP.
figures/ contains the architecture and statistical graphics.

Data scope
----------
The input is the HBN L100 BDF distribution and corresponding BIDS
metadata. Source data remain subject to HBN access conditions. The
repository excludes participant-level predictions, recordings, model
checkpoints and split identifiers. R9 is excluded from this analysis.
