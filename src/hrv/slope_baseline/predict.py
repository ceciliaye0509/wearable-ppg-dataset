"""Frozen QPPGfast maximum-upstroke-slope baseline, one raw PPG window."""
import argparse
import json
import numpy as np
from scipy.signal import butter, filtfilt
from hrv.common.signals import _rawslots_to_grid
from hrv.hf_rawslot.baseline import _strict_interp100_channel
from hrv.common.ppg import _choose_polarity_detector
from hrv.common.rr import _correct_ibi_artifacts_with_ratio
from .locator import locate_slope


def predict(timestamps_ms, values, start_ms, device):
    """Return frozen PRV metrics from a native timestamped, single-channel PPG.

    Timestamps must be ordered, in milliseconds, and cover the window plus
    available context. Returns NaN for a rejected or uncomputable window.
    """
    if device not in ('Earring', 'Ring', 'Watch'):
        raise ValueError('device must be Earring, Ring, or Watch')
    t, x = np.asarray(timestamps_ms), np.asarray(values)
    if t.ndim != 1 or x.ndim != 1 or len(t) != len(x):
        raise ValueError('timestamps and values must be equal-length 1D arrays')
    grid = float(start_ms) + np.arange(30000) * 10.
    a = np.searchsorted(t, start_ms - 500, 'left')
    b = np.searchsorted(t, start_ms + 300500, 'right')
    raw, mask, ts, ratio = _rawslots_to_grid(x[a:b], t[a:b], grid, slot_tolerance_ms=5.)
    arrays = dict(ppg_grid_timestamp_ms=grid[None],
                  ppg_rawslot_values=raw.astype(np.float32)[None,None,None],
                  ppg_rawslot_mask=mask[None,None,None],
                  ppg_rawslot_timestamp_ms=ts[None,None,None],
                  ppg_rawslot_valid_sample_ratio=np.asarray([[[ratio]]], np.float32))
    waveform, g, _, _, gap = _strict_interp100_channel(arrays, 0, 0, 0, max_gap_ms=100.)
    result = dict(rmssd_ms=float('nan'), sdnn_ms=float('nan'), status='input_rejected',
                  events=0, fallbacks=0, max_support_gap_ms=float(gap))
    if len(waveform) < 50:
        return result
    b, a = butter(2, [.7 / 50, 3.5 / 50], btype='band')
    filtered = filtfilt(b, a, waveform.astype(float), padtype='odd', padlen=300)
    fid, oriented, *_ = _choose_polarity_detector('qppgfast', filtered, g, 100.,
                                                  common_band=None, polarity_mode='peak_train')
    pos, valid = locate_slope(oriented, fid['peak'], fid['foot'],
                              'peak' if device == 'Earring' else 'foot')
    times = np.interp(pos, np.arange(len(g)), g - g[0])
    ibi = np.diff(times)
    nn = ibi[np.isfinite(ibi) & (ibi >= 300) & (ibi <= 2000)]
    result.update(events=len(pos), fallbacks=int((~valid).sum()), status='too_few_ibi')
    if len(nn) >= 3:
        corrected, _ = _correct_ibi_artifacts_with_ratio(nn, threshold=.2)
        result.update(rmssd_ms=float(np.sqrt(np.mean(np.diff(corrected)**2))),
                      sdnn_ms=float(np.std(corrected, ddof=1)), status='ok')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ppg-npz', required=True, help='Native PPG NPZ with timestamp and ppg_green/ppg_ir')
    parser.add_argument('--start-ms', type=float, required=True, help='Absolute window start in milliseconds')
    parser.add_argument('--device', choices=['Earring', 'Ring', 'Watch'], required=True)
    parser.add_argument('--channel', choices=['ppg_green', 'ppg_ir'], required=True)
    args = parser.parse_args()
    with np.load(args.ppg_npz, allow_pickle=False) as data:
        result = predict(data['timestamp'], data[args.channel], args.start_ms, args.device)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
