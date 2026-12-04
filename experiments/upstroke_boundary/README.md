# Upstroke and ECG boundary research snapshot

This non-blind 2026-11-24 run is not the frozen segment250 baseline. `slope.py` is the actual maximum-upstroke locator; `run_snapshot.py` and `summarize_snapshot.py` preserve execution and scoring logic. The snapshot has machine-specific absolute paths and imports historical analysis modules and data not packaged here; it is an audit reference, not a portable rerun command.

The experiment uses 100 ms strict input gaps, 0.7–3.5 Hz, a revised ECG tail candidate, and 12,766 eligible ECG windows. [Scores](../../results/experimental_upstroke/scores.csv) and [participant-level paired audit](../../results/experimental_upstroke/paired_participant_summary.csv) are provided. Differences mix several changes. Fixed-ECG common-window paired analyses support RMSSD improvements for Earring and Ring; Watch uncertainty intervals cross zero.
