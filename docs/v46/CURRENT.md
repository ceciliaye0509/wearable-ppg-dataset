# Current v4.6 release and baseline

The [published independent segment250 release](https://huggingface.co/datasets/snowballlab/HRV/tree/main/synced_3device_rawaligned_training_v4_6_stride30_rawslots_compact_20261124) was rebuilt from raw data at Multisite-PPG revision `126068a2b550a935d3503d15169f79c3dd02c368` and published at HRV commit `b562efd3eb5bc1e5d94c088bc69fb0dc61f15536`. It contains 20 participant files, 18,131 candidate windows and 12,767 eligible ECG windows across 18 participants. Eligibility requires `ecg_label_qc_pass` and finite corrected RMSSD and SDNN. The ECG targets are corrected NN proxies; full raw ECG waveforms are not included. See [fields](FIELD_DICTIONARY.md).

PPG raw slots are unfiltered. Segment250 allows supported gaps up to 250 ms and guards newly created boundaries by 3 seconds. Consumers must honor segment plans and masks. The generated shards and published participant NPZs have different packaging. The baseline loader streams large arrays in the latter; only load trusted NPZ files because variable-length arrays use pickle.

The earlier segment250 QPPGfast baseline uses 0.7–3.5 Hz, peak for Earring and foot for Ring/Watch, interval correction and no cross-segment successive differences. The [comparison table](../../results/v46/baseline_comparison.csv) uses 12,767 eligible windows as denominator and metrics on each channel's successful paired windows. Earring green: 12,580 successful, RMSSD MAE 29.22 ms / r 0.537, SDNN MAE 10.63 ms / r 0.852. Windows overlap.

As of 2026-12-04, the [maximum-upstroke method](../frozen_slope_baseline/README.md) is the frozen baseline. Its reported evaluation is non-blind and uses a different strict-gap rule and ECG boundary candidate; differences cannot be attributed solely to the fiducial change.

The release was compared window-by-window against an independent run for identity, eligibility, reason, peaks and HRV, and all serialized fields were read back. This does not establish beat-level clinical truth.
