# v4.6 participant NPZ field dictionary

All window-indexed arrays have a leading dimension equal to the participant's
window count. Device axis order is Earring, Ring, Watch; channel axis order is
green, IR. PPG grid has 30,000 points at 100 Hz over each 300-second window.

| Field | Description |
|---|---|
| `participant`, `devices`, `channels`, `target_fs`, `window_sec`, `stride_sec`, `config_json` | Participant and dataset configuration. |
| `source_window_index`, `original_candidate_window_index` | Stable published index and index in the original candidate-window sequence. |
| `ppg_window_t0_ms`, `ppg_window_t1_ms`, `ppg_grid_timestamp_ms` | Absolute window boundaries and absolute regular-grid timestamps. |
| `ppg_rawslot_values` | Source observations placed into nearby grid slots. No frequency filter; source QC can mask conflicts and plateaus. |
| `ppg_rawslot_mask`, `ppg_rawslot_timestamp_ms`, `ppg_rawslot_valid_sample_ratio` | Rawslot presence after source QC, actual observation times, and observed fraction. |
| `ppg_resampled_values`, `ppg_resampled_mask`, `ppg_resampled_valid_sample_ratio` | Bounded interpolated model view and its support. The support mask includes samples that may serve only as context. |
| `ppg_baseline_retained_mask`, `ppg_model_retained_mask` | Retained regions allowed for baseline and model consumers after segment-boundary guards. |
| `ppg_baseline_usable`, `ppg_model_usable`, `ppg_requires_split` | PPG-only input eligibility and long-gap split decision per device/channel. |
| `ppg_segments_json` | Per-window nested 3-device × 2-channel JSON entries, each with `baseline` and `model` lists. Segment absolute time bounds `lo`/`hi` include signal context; `keep_lo`/`keep_hi` bound retained outputs. Anchor indices `a`/`b` refer to the ordered observed raw anchor sequence. |
| `ppg_observation_review_required` | Diagnostic flag based on discrepancy between retained ECG and full-window ECG HRV. The default release does not use it to exclude windows. |
| `accel_mean_mag`, `accel_motion_mean_mag` | Per-device acceleration summaries. |
| `ecg_label_qc_pass`, `ecg_label_qc_reason`, `ecg_startup_route` | Final ECG eligibility, rejection reasons, and guarded startup path. |
| `ecg_r_peak_times_abs_ms`, `ecg_r_peak_times_rel_ms`, `ecg_r_peak_indices_grid` | Variable-length ECG R-peak time/index arrays for each window. |
| `ecg_r_peak_amplitudes_raw`, `ecg_r_peak_amplitudes_corrected` | Native ECG peak amplitudes before and after the frozen polarity operation. |
| `ecg_rr_intervals_uncorrected_ms`, `ecg_rr_intervals_corrected_ms` | Variable-length uncorrected RR and corrected NN-proxy intervals. |
| `ecg_rmssd_*_ms`, `ecg_sdnn_*_ms`, `ecg_mean_ibi_*_ms` | Full-window uncorrected/corrected HRV values; rejected windows have NaN targets. |
| `ecg_hr_bpm_*`, `ecg_rr_cv_*`, `ecg_valid_sample_ratio`, `ecg_valid_ibi_ratio`, `ecg_ibi_correction_ratio`, `ecg_peak_count` | ECG summary and eligibility diagnostics. |

Underscores `*` denote the `corrected` and `uncorrected` variants as present.
Use the explicit baseline/model segment plan and corresponding mask; the two
are not interchangeable. PPG values are not ECG waveforms.
