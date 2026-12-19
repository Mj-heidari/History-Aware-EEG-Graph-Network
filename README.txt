HBN contrast change detection | V6 exploratory raw EEG study

Local execution
Open HBN_V6 in VS Code. Use the existing V5 interpreter or a dedicated Python
3.11/3.12 environment. Run install.py only if dependencies are missing.
Select Run Python File on check.py, then run.py. No command-line arguments.
The root in settings.py is D:\EEG_Dataset\HBN_100Hz. R4_L100_bdf, R5_L100_bdf
and R7_L100_bdf must be present. R9 is excluded. Keep V4 and V5 separate.

Allow roughly 10 GB of free space beyond the source data. The cache and
memory-mapped windows use about 5 GB for 40,000 trials. CUDA is detected
automatically. BATCH defaults to 64. Lower it before starting if necessary.
A full run trains nine neural variants with three seeds and three outer
folds (81 fits), plus tree models. Completed seed files are reused when the
code, versions, device type and input audit match. An interrupted seed
restarts. Use the same interpreter and files to resume. Avoid simultaneous
runs in the same folder. A final message identifies outputs/V6_results.zip.

Sharing and storage
V6_results.zip holds analysis tables, trial predictions, evaluation figures,
attribution summaries and seed arrays. Participant identifiers are replaced
with local codes, but the file still contains individual data. Keep it
private and respect data-use restrictions. No raw EEG, original IDs, file
paths, split listings, serialized models or model weights are required for
the analysis ZIP. The outputs directory also contains private data and
a detailed recording audit. Do not publish that directory.

Study specification
This development study follows the earlier V4 R9 evaluation. It has no fresh
external holdout. Each release is evaluated using models learned from the
other two. A fixed participant split reserves 15% of each outer training pool
for stopping and classifier cutoffs. The other participants supply all
fitted transformations, self-supervised pretraining, tree fits and supervised
network training. Inner scores select the minimum participant log MAE, with
12 epochs maximum and patience four. Evaluation participants supply only
past observations for their individual histories. No test-label fine tuning.

A retained trial has exactly one target in the trial interval. RT is the first
subsequent response in [0.15, 2.4) seconds before the next start. Correct and
incorrect responses are eligible. Require at least one previous response and
ten scored trials per person. Exclusions condition results on response and
data availability. The task is retrospective, conditional on target timing.
Source preprocessing may use information beyond the extraction window.

Each window ends strictly before target onset and includes 250 samples
entirely within the same trial. The order is E1 to E128 at 100 Hz. Missing
and marked-bad electrodes are zero filled. At least 96 available electrodes
and 90 nonflat traces are required. The pipeline uses a sample-wise median
reference, 1–40 Hz fourth-order Butterworth forward-backward filtering inside
each window and a running per-electrode RMS based on earlier windows only.
The initial scale is 15 microvolts. Update weight is 0.15 after each window.
Clipping limits extreme values. These steps do not eliminate muscle or
ocular confounds. Inspect outputs/recordings.csv for losses and errors.

Forecasts
The shared tree offsets model log RT with absolute loss and slow-response
log odds with binary boosting. Inner training offsets are grouped out-of-fold.
All models receive the same behavioral information, including prior RTs,
correctness, history length, time since response, trial timing, foreperiod,
and the running threshold. No current response or correctness is an input.
A slow response exceeds the empirical 80th percentile of the previous
5–20 retained responses within that run. Before five prior responses, only
the regression objective applies. This proxy measures relative slowing.
It cannot diagnose a lapse of attention.

tree            Behavioral gradient boosting
behavior        Behavioral neural corrections to both tree offsets
eegnet          Compact EEGNet-style depthwise and separable convolution
shallow         ShallowConvNet-style squaring and log power
tcn             Dilated temporal residual convolutions
conformer       EEG Conformer-style convolutions and transformer attention
selective       Input-dependent diagonal recurrent state
graph_scratch   Dynamic electrode attention without pretraining
graph_static    Electrode-ID attention with pretraining
graph_ssl       Input-dependent graph with selective state and pretraining

All architecture names denote study-specific adaptations. No external
pretrained weights are loaded. The graph processes EEG with three temporal
filter lengths, electrode attention, pooled time tokens, a diagonal state
recurrence and temporal attention. Three training-only self-supervised
epochs predict five unmasked spectral power summaries from masked EEG.
The static variant uses electrode IDs for queries and keys. Its values
and electrode pooling still depend on the input. All neural variants use
Smooth L1 (beta 0.025) plus 0.12 times binary cross-entropy, inverse trial
count weights and mean log predictions/logits over seeds 2026–2028.

Interpretation
Primary exploratory contrast is graph_ssl minus behavior on participant
mean log MAE. Compare with tree too. Negative differences favor graph_ssl.
The two graph ablations assess the importance of pretraining and adaptive
edges. Classification is secondary. Its cutoff maximizes Youden's J in
inner validation. Report AUROC, average precision (AP), prevalence,
sensitivity, specificity, balanced accuracy and Brier score. Pooled scores
are trial weighted. within_person.csv excludes individuals with only one
class. Positive AUROC and AP differences favor the graph. Intervals use
5,000 paired participant bootstrap draws conditional on the fitted models.
These are unadjusted descriptive intervals, ignoring shared training folds.

trial_alignment.csv compares the same graph with current versus previous
scored EEG while keeping the current behavioral variables fixed. Each run's
first scored row is omitted. This is a timing sensitivity analysis. Adjacent
EEG can remain correlated. error_decomposition.csv partitions participant
log MSE into a weighted mean squared run bias and within-run centered MSE.
Complete-run means appear only in scoring. This is not a decomposition of MAE.
Attributions average absolute input times gradient on up to 384 held-out
windows per fold. Electrode and time summaries normalize each task and
release to mean one. They measure local model sensitivity, not causation.

Optional scripts
smoke.py uses pyedflib in addition to requirements.txt. It creates a temporary
synthetic study and checks export and resume, without reading the data root.
pilot.py and pilot_neural.py reproduce behavior-only benchmarks from the V5
development.zip one level above HBN_V6. The former uses the complete training
pool and grouped out-of-fold cutoffs. The latter uses inner stopping splits.
Neither archive pilot has foreperiod or context-only first trials.
previous_runs.py reads locked_R9.zip and development.zip one level above
HBN_V6 to reproduce the post-hoc V4 and V5 decomposition. The main run does
not need any historical ZIP file. Only check.py and run.py are needed.
