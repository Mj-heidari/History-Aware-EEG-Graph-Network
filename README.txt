HBN contrast change detection | V5 exploratory study

Open the extracted HBN_V5 folder in VS Code. Use the same Python environment
as V4. If dependencies are missing, install requirements.txt in a separate
environment with install.py. Run check.py, then run.py. The default BDF root
is D:\EEG_Dataset\HBN_100Hz. Results go to outputs/development in this folder.
A repeat run overwrites this folder's metrics and weights. Keep V4 separate.

This follow-up was designed after observing V4 R9 results. The only releases
used here are R4, R5 and R7. Each is evaluated once with the other two used
for training, without checkpoint selection on the evaluation release. The
evaluation is internal and exploratory. An independent claim for V5 needs
fresh, disjoint participants after the model design has been fixed. Preserve
the original R9 results and distinguish them from all V5 estimates.

Outcome and windows
The V4 event and inclusion rules remain in force. Each prediction uses a
two-second 100 Hz EEG window ending before the target, at least one previous
eligible response and at most ten prior EEG windows in the same run. Each
participant needs ten scored trials. No future responses enter the model.
The target is natural log RT in seconds. Subtracting the same rolling personal
median from outcome and forecast leaves absolute log error unchanged.
Released data may have been filtered before window extraction. The protocol
is retrospective and does not establish real-time or site generalization.

Predictors
rolling             Median of up to five earlier log RTs.
squared_tree        Behavioral gradient boosting, squared-error loss.
median_tree         Same features, absolute-error loss.
behavior_memory     No EEG. Query past outcomes using behavior and lag.
current_graph       Current EEG added to query and readout.
unpaired_graph      Current EEG plus a pooled summary of earlier EEG.
paired_graph        Current EEG queries past EEG keys and paired outcome values.

The 19 behavioral features include one-step history, time since response,
elapsed time, trial position, correctness summaries, deviation from earlier
median and trailing log RT statistics at 3, 5, 10 and 30 trials. Each neural
model corrects the median tree. Grouped five-fold offsets are computed only
inside each training partition. Training uses Smooth L1 with beta 0.025 on
log RT, inverse participant trial counts, 12 fixed epochs and three seeds.
Predictions average log RT before conversion to milliseconds. The graph uses
six regions and ten features per region. Five full-window spectral features
are augmented by late-minus-early changes across the two one-second halves.
The graph has four heads and learned regional edge biases. The temporal
attention receives previous log RT, correctness and elapsed lag. When the
previous EEG vectors are averaged, individual EEG-outcome alignment is lost.

Primary exploratory contrast
Compare paired_graph with behavior_memory on mean participant log MAE.
Use median_tree to test whether acquiring EEG helps relative to the robust
tree alone. Compare current_graph and unpaired_graph with paired_graph to
assess temporal context and pairing. A gain over squared_tree alone cannot
support an EEG claim. Report all seven models and all three release scores.

metrics.csv and by_release.csv summarize the same held-out predictions.
paired.csv is paired_graph minus each control. Negative favors paired_graph.
Intervals are descriptive 95% percentiles from 5,000 participant resamples,
conditional on these fits, without correction for multiple comparisons or
overlapping training folds. Predictions and seed predictions are in log seconds.
A complete run ends with complete.json. Keep trial-level files local.

Archive pilot
pilot.py is optional. Place selective_rank_2028.zip one level above HBN_V5 or
supply its path as the first argument. pilot_metrics.csv contains aggregate
development results. This pilot reconstructs history from scored V4 rows only.
V4 omitted the first retained response in each run from split.csv, so the first
scored row has missing prior values in the pilot. The trees handle them natively.
run.py builds histories before removing context-only rows and can differ.
The archive contains no regional EEG values. The pilot measures behavior only.
