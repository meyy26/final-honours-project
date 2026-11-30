import os

# =====================================================================
# PROTOCOL v3: single source of truth. Don't hard-code these elsewhere.
# =====================================================================
PROTOCOL = "v3"

# --- paths (features already match this protocol, so they are reused as they are) ---
ROOT = os.path.expanduser("~/eeg-mlp")
RAW_DIR = os.path.expanduser("~/chbmit")
FEATURE_DIR = os.path.join(ROOT, "data", "features")      # 252 features, 4 s windows, no overlap, 60 Hz notch
WAVELET_DIR = os.path.join(ROOT, "data", "wavelet")
SETSVD_DIR = os.path.join(ROOT, "data", "setsvd")
LABEL_DIR = os.path.join(ROOT, "data", f"labeled_{PROTOCOL}")
RESULT_DIR = os.path.join(ROOT, "results", PROTOCOL)
MODEL_DIR = os.path.join(ROOT, "models", PROTOCOL)

# --- patients ---
EXCLUDE_PATIENTS = ["chb13", "chb24"]                      # channel changes / no clock times
SAME_PERSON = {"chb01": "chb21", "chb21": "chb01"}         # never train on one when testing the other
MIN_SEIZURE_EVENTS = 3                                     # minimum eligible events for a whole-event split
LOCKED_PATIENTS = ["chb04", "chb08", "chb15", "chb20"]   # every 4th usable patient, fixed before selection

# --- signal and windows: 4 s, no overlap ---
FS = 256
CHANNELS = ["FP1-F7","F7-T7","T7-P7","P7-O1","FP1-F3","F3-C3","C3-P3","P3-O1",
            "FP2-F4","F4-C4","C4-P4","P4-O2","FP2-F8","F8-T8","T8-P8","P8-O2",
            "FZ-CZ","CZ-PZ"]
NOTCH = 60.0
BANDPASS = None
WIN_SEC = 4
STRIDE_SEC = WIN_SEC                                       # no overlap
WINDOWS_PER_HOUR = 3600 // STRIDE_SEC                      # 900

# --- seizure events and labels ---
MERGE_GAP_SEC = 30 * 60               # seizures closer than this (end of one to start of next) merge into ONE event:
                                      # onset = first onset, end = last end
SPH_SEC = 5 * 60                      # warning must come at least this long before onset
SOP_SEC = 30 * 60                     # a warning is valid if onset follows within this period
PREICTAL_NEAR_SEC = SPH_SEC           # preictal = 35 to 5 min before onset (label 1)
PREICTAL_FAR_SEC = SPH_SEC + SOP_SEC
POSTICTAL_SEC = 5 * 60                # excluded after each event (label -1)
INTERICTAL_MIN_DIST_SEC = 3 * 3600    # interictal (label 0) = at least this far from any seizure event
LEAD_MIN_GAP_SEC = PREICTAL_FAR_SEC + POSTICTAL_SEC   # 40 min: an event is an eligible test target only if its preictal period
                                      # does not overlap the previous event's ictal or postictal time
# every other window is excluded (label -1)

# --- splits: one seizure event held out for testing ---
TEST_UNIT = "seizure_event"
TEST_INTERICTAL = "temporal_block"    # interictal windows cut into one contiguous time block per eligible event
VAL_UNIT = "seizure_event"            # one whole event (the latest of the non-test events) and its interictal block
ALARM_REFRACTORY_SEC = 30 * 60
SPLIT_BUFFER_SEC = 30 * 60            # windows this close to a test window, or to the train/validation boundary, are dropped
NORMAL_TO_PRE_RATIO = 10              # training windows only; validation and test sets are never rebalanced
MIN_WINDOWS_PER_CLASS = 20            # minimum per class in the test and validation sets, else the fold is skipped
SEEDS = (0, 1, 2)

# --- evaluation ---
THRESHOLD_RULE = "fa_target"          # lowest threshold keeping validation false alarms/hour at or below the target
FA_TARGET_PER_HR = 1.0
ALARM_REFRACTORY_SEC = 30 * 60        # no new alarm for this long after an alarm
SMOOTH_SEC_OPTIONS = (4, 20, 40, 80)  # causal moving average; choose ONE on development patients, then freeze
SMOOTH_WINDOWS = tuple(max(1, s // STRIDE_SEC) for s in SMOOTH_SEC_OPTIONS)
# Seizure predicted = an alarm inside the preictal period. False alarm = an alarm in interictal test data.
# Report per patient first (AUROC, seizure sensitivity, false alarms/hour), then mean and median across patients.

# --- features ---
BANDS = {"delta": (0.5, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "gamma": (30, 45)}
WAVELET = "db4"
WAVELET_LEVEL = 5

# --- sanity checks ---
assert PREICTAL_NEAR_SEC < PREICTAL_FAR_SEC
assert INTERICTAL_MIN_DIST_SEC >= POSTICTAL_SEC
assert MERGE_GAP_SEC <= LEAD_MIN_GAP_SEC
# --- final evaluation (appended) ---
EVAL_K = 5                                   # smoothing length in windows (5 x 4 s = 20 s), fixed on development patients
FA_TARGETS = (0.1, 0.2, 0.5, 1.0)            # validation false-alarm targets, alarms per hour
SCORES_DIR = os.path.join(ROOT, "scores", PROTOCOL)   # raw per-fold scores, so metrics can be recomputed without retraining

# --- v4: transfer learning (appended) ---
V4_RESULT_DIR = os.path.join(ROOT, "results", "v4")
V4_SCORES_DIR = os.path.join(ROOT, "scores", "v4")
FT_EVENTS = (1, 2)          # number of earliest usable events used for fine-tuning
FT_LR = 1e-4                # fine-tuning learning rate (pretraining uses 1e-3)
FT_EPOCHS = 30
