from matplotlib import pyplot as plt
from datamatrix import operations as ops, series as srs
import numpy as np
from scipy.stats import percentileofscore
import mne
from mne.channels.layout import _find_topomap_coords
from matplotlib.colors import Normalize
from matplotlib.patches import Circle
from constants import (EEG_CHANNELS, PLOT_WINDOW, N_PERMUTATIONS, ALPHA,
                       PLOT_TIME_MS, COLOR_REAL, COLOR_PERMUTED,
                       SAMPLE_DURATION_MS)


def single_permutation(dm, shuffle_by):
    """Create a single shuffled permutation of constriction-locked signals.

    Shuffles t_max_constrict within groups defined by ``shuffle_by``,
    preserving the link between t and v within each group. Then re-locks all
    available signals to the shuffled time points.

    Parameters
    ----------
    dm : DataMatrix
        The data. Modified in place.
    shuffle_by : list of BaseColumn
        Columns to split by when shuffling.
    """
    dm.t_max_constrict_shuffle = int
    dm.v_max_constrict_shuffle = int
    for *_, sdm in ops.split(*shuffle_by):
        shuffle_sdm = ops.shuffle(sdm)
        dm.t_max_constrict_shuffle[sdm] = shuffle_sdm.t_max_constrict
        dm.v_max_constrict_shuffle[sdm] = shuffle_sdm.v_max_constrict
    signal_cols = [
        ('erg', 'erg_constrict_shuffle'),
        ('erg_lower', 'erg_lower_constrict_shuffle'),
        ('erg_upper', 'erg_upper_constrict_shuffle'),
        ('erp_occipital', 'erp_occipital_constrict_shuffle'),
        ('pupil', 'pupil_constrict_shuffle'),
    ]
    for ch in EEG_CHANNELS:
        signal_cols.append((f'erp_{ch}', f'erp_{ch}_constrict_shuffle'))
    for src_col, dst_col in signal_cols:
        if not hasattr(dm, src_col):
            continue
        locked, zero_point = srs.lock(
            dm[src_col], lock=dm.t_max_constrict_shuffle)
        dm[dst_col] = locked[
            :, zero_point + PLOT_WINDOW[0]:zero_point + PLOT_WINDOW[1]
        ]


def run_permutation_test(dm, shuffle_by, col='erg_constrict',
                         ylabel='ERG (µV)', plot_effect_size=False,
                         skip_permuted_lines=10):
    """Run a constriction-locked permutation test and plot the result.

    Parameters
    ----------
    dm : DataMatrix
        The data to analyze. Modified in place (shuffle columns added).
    shuffle_by : list of BaseColumn
        Columns to split by when shuffling.
    col : str
        The constriction-locked column to test.
    ylabel : str
        Label for the y-axis.
    skip_permuted_lines : int
        If 10, only 1 in ten permutations are plotted. This is to reduce visual
        clutter.

    Returns
    -------
    dict
        Keys:
        - ``effect_size``: array of point-wise |z| values
        - ``mean_effect_size_sig``: mean |z| across significant time points
          (NaN when there are no significant points)
        - ``mean_effect_size_all``: mean |z| across all time points
        - ``sig``: boolean array indicating significant time points
        - ``percentiles``: array of percentile scores per time point
    """
    real = dm[col].mean
    fake = np.empty([N_PERMUTATIONS, len(real)])
    for n in range(N_PERMUTATIONS):
        single_permutation(dm, shuffle_by)
        fake[n] = dm[col + '_shuffle'].mean
    percentiles = np.array([
        percentileofscore(fake[:, i], real[i]) for i in range(len(real))
    ])
    sig = ((percentiles <= 100 * ALPHA / 2)
           | (percentiles >= 100 * (1 - ALPHA / 2)))
    # Effect size: |z-score| at each time point
    fake_mean = fake.mean(axis=0)
    fake_std = fake.std(axis=0, ddof=1)
    # Avoid division by zero; set effect size to 0 where std is 0
    with np.errstate(divide='ignore', invalid='ignore'):
        effect_size = np.where(fake_std > 0,
                               np.abs(real - fake_mean) / fake_std, 0.0)
    mean_es_all = np.mean(effect_size)
    mean_es_sig = np.mean(effect_size[sig]) if sig.any() else np.nan
    # ---- Plotting --------------------------------------------------------
    plt.plot(PLOT_TIME_MS, np.swapaxes(fake[::skip_permuted_lines], 0, 1),
             color=COLOR_PERMUTED, alpha=.01)
    half = SAMPLE_DURATION_MS / 2
    for i in range(len(real)):
        if sig[i]:
            t = PLOT_TIME_MS[i]
            plt.axvspan(t - half, t + half, color=COLOR_REAL, alpha=0.15)
    plt.plot(PLOT_TIME_MS, fake_mean, color=COLOR_PERMUTED,
             label='Permuted mean')
    plt.plot(PLOT_TIME_MS, real, color=COLOR_REAL, label='Real')
    plt.axvline(0, color='black', linestyle=':')
    plt.ylabel(ylabel)
    plt.legend(frameon=False)
    plt.xlim(PLOT_TIME_MS[0], PLOT_TIME_MS[-1] + SAMPLE_DURATION_MS)
    plt.xlabel('Time relative to max. constriction (ms)')    
    return {
        'effect_size': effect_size,
        'mean_effect_size_sig': mean_es_sig,
        'mean_effect_size_all': mean_es_all,
        'sig': sig,
        'percentiles': percentiles,
    }
    

def plot_effect_size_topomap(effect_sizes, cmap='RdYlBu_r', vmin=None,
                              vmax=None, title=None, ax=None, show=True,
                              window=None):
    """Plot a topomap of mean effect sizes.

    The ERG channel (key ``'erg'``) is rendered as two extra electrode markers
    placed above Fp1 / Fp2 — i.e. next to the nose in the standard top-down view.

    Parameters
    ----------
    effect_sizes : dict
        Channel name → scalar or array-like of effect sizes.  The *mean* of each 
        entry is colour-mapped.  Use the key ``'erg'`` for the ERG.
    cmap : str
        Matplotlib colour-map name.
    vmin, vmax : float | None
        Colour limits.  Derived from the data when *None*.
    title : str | None
    window : tuple(int, int) | None
        Optional ``(start, end)`` index range to slice each effect-size array
        before computing the mean.  When *None* the full array is used.

    Returns
    -------
    fig, ax
    """
    def _mean(arr):
        s = slice(*window) if window is not None else slice(None)
        return np.asarray(arr)[s].mean()

    # Recode channels names to MNE standard, and get montage info
    mne_names = [ch.replace('FP', 'Fp') for ch in EEG_CHANNELS]
    info = mne.create_info(ch_names=mne_names, sfreq=256, ch_types='eeg')
    info.set_montage(mne.channels.make_standard_montage('standard_1020'))

    # --- mean effect size per EEG channel --------------------------------
    eeg_vals = [_mean(effect_sizes[ch]) for ch in EEG_CHANNELS]
    erg_val = _mean(effect_sizes['erg'])

    # --- colour limits ---------------------------------------------------
    all_v = list(eeg_vals)
    all_v.append(erg_val)
    if vmin is None:
        vmin = float(np.nanmin(all_v))
    if vmax is None:
        vmax = float(np.nanmax(all_v))

    # --- EEG topomap -----------------------------------------------------
    fig, ax = plt.subplots(figsize=(6, 6))
    im, _ = mne.viz.plot_topomap(eeg_vals, info, axes=ax, show=False,
                                 vlim=(vmin, vmax), cmap=cmap, contours=0,
                                 sensors=True, image_interp='linear')

    # --- ERG markers -----------------------------------------------------
    pos_2d = _find_topomap_coords(info, picks='eeg')
    fp1_xy = pos_2d[mne_names.index('Fp1')]
    fp2_xy = pos_2d[mne_names.index('Fp2')]

    # Push outward from head centre to sit just above the forehead
    def _push_outward(xy, factor=1.13):
        r = np.linalg.norm(xy)
        return xy / r * (r * factor) if r > 0 else xy

    erg1 = _push_outward(fp1_xy)
    erg2 = _push_outward(fp2_xy)

    norm = Normalize(vmin=vmin, vmax=vmax)
    cmap_obj = plt.colormaps[cmap]
    erg_colour = cmap_obj(norm(erg_val))

    radius = 0.006
    for xy in (erg1, erg2):
        ax.add_patch(Circle(
            xy, radius, fc=erg_colour, ec='black', lw=1.5, zorder=10,
        ))

    # --- colour bar & title ----------------------------------------------
    fig.colorbar(im, ax=ax, label='Mean effect size (|z|)', shrink=0.6,
                 pad=0.02)
    if title:
        ax.set_title(title, fontsize=13, pad=15)
    plt.tight_layout()
    return fig, ax
