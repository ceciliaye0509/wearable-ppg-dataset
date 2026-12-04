# Independent v4.6 release build snapshot

The original build wrapper and launcher are preserved for provenance. They use machine-specific paths, a pinned Docker image, raw input identities, ECG review references and per-window comparison files that are not all distributed in this repository; they are not a portable standalone rerun. The published dataset includes its original source snapshot, reference files, checksums, receipts and runtime metadata. See the release link in [current status](../../docs/v46/CURRENT.md).

The snapshot bundled with the release also contained experimental 0.5–10 Hz baseline and high-pass model code from its build environment. These are not the frozen 0.7–3.5 Hz baseline; the dataset generation code itself was used for the independent rebuild. Keep this distinction when reusing that snapshot.
