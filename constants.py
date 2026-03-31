import sys
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt

# --- Add command-line support for BRANCH ---
def get_branch():
    """Get the branch name from command line arguments or use default."""
    for arg in sys.argv:
        if arg.startswith("--branch="):
            return arg.split("=")[1]
    return "main"

BRANCH = get_branch()

# --- Signal properties ---
SAMPLING_FREQ = 250                                     # Hz
PRE_STIMULUS_MS = 100                                   # ms before onset

# --- Path helpers ---
def get_checkpoint_dir():
    """Returns the path to the checkpoint directory for the current branch."""
    return Path("checkpoints") / BRANCH

def get_output_dir(ext="png"):
    """Returns the path to the output directory for the current branch and extension."""
    return Path("output") / BRANCH / ext

# --- Constriction detection ---
SEARCH_WINDOW = (40, 220)              # search window (samples)
SEARCH_SMOOTH_WINLEN = 3               # smoothing kernel (samples)
V_MAX_CONSTRICT_RANGE = (-.08, -.005)  # valid velocity range
SEARCH_MARGIN = 5                      # edge margin (samples)

# --- Constriction-locked analysis ---
LOCKING_EVENT = 'peak'
PLOT_WINDOW = (-50, 50)                # samples around lock point
N_PERMUTATIONS = 2000                  # Reduce to speed up analysis
ALPHA = .0005                          # .0005 with a 100 sample window corresponds
                                       # to a bonferroni-corrected alpha of .05

# --- Visualization ---
DOWNSAMPLE_FACTOR = 500
HIGHPASS_FREQ_MIN = 5       # Hz
N_VELOCITY_BINS = 10
FIG_SINGLE = (6, 4)
FIG_DOUBLE = (10, 4)
FIG_LARGE = (10, 10)

# --- EEG ---
EEG_CHANNELS = ['FP1', 'FPz', 'FP2', 'F7', 'F3', 'Fz', 'F4', 'F8', 'FC1', 'FC2',
                'T7', 'C3', 'Cz', 'C4', 'T8', 'CP1', 'CP2', 'P7', 'P3', 'Pz', 'P4',
                'P8', 'POz', 'O1', 'Oz', 'O2']
TOPOMAP_WINLEN = 10  # samples

# --- Derived constants ---
SAMPLE_DURATION_MS = 1000 / SAMPLING_FREQ               # 4 ms per sample
T0_SAMPLE = int(PRE_STIMULUS_MS / SAMPLE_DURATION_MS)   # onset sample (25)
PLOT_N_SAMPLES = PLOT_WINDOW[1] - PLOT_WINDOW[0]
PLOT_ZERO_IDX = -PLOT_WINDOW[0]
PLOT_TIME_MS = (np.arange(PLOT_WINDOW[0], PLOT_WINDOW[1])
                * SAMPLE_DURATION_MS)
CONSTRICT_X0_S = PLOT_WINDOW[0] / SAMPLING_FREQ    # for tst.plot
STIMULUS_X0_S = -PRE_STIMULUS_MS / 1000            # for tst.plot
N_EEG_CHANNELS = len(EEG_CHANNELS)

# --- Plot style ---
plt.rcParams.update({
    'font.family': 'Roboto Condensed',
    'font.size': 10,
    'axes.titlesize': 10,
    'axes.labelsize': 10,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 9,
    'figure.dpi': 150,
})
COLOR_REAL = '#2ca02c'
COLOR_PERMUTED = '#d62728'
COLOR_UPPER = '#1f77b4'
COLOR_LOWER = '#2ca02c'