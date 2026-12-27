"""Filters shared by the model and experiment sides of the comparison."""
import numpy as np
from scipy.signal import butter, sosfiltfilt

BANDS = {"1.5-5 kHz": (1500.0, 5e3), "5-20 kHz": (5e3, 20e3)}
WINDOWS = {"1.3-2.3 ms": (1.3, 2.3), "2.3-4.3 ms": (2.3, 4.3), "6.3-9.3 ms": (6.3, 9.3)}   # after the arrival at the gauge


def band_rms(t_ms, x, fs, sigma_n):
    """{(band, window): rms of x / sigma_n}; windows the record does not hold are left out."""
    out = {}
    for band, (lo, hi) in BANDS.items():
        y = sosfiltfilt(butter(3, [lo, hi], btype="band", fs=fs, output="sos"), x - x.mean())
        for win, (a, b) in WINDOWS.items():
            if t_ms[-1] >= b - 0.05:
                out[band, win] = y[(t_ms >= a) & (t_ms < b)].std() / sigma_n
    return out


def lowpass(x, hz, fs):
    return sosfiltfilt(butter(4, hz, fs=fs, output="sos"), x)
