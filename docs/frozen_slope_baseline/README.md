# 冻结 baseline：QPPGfast + 最大上升斜率

2026-12-04 冻结。输入为单个设备的 green 或 IR 原始 PPG；输出为该 300 秒窗口的 PRV RMSSD/SDNN。每个通道独立处理。

数据集流程见 [dataset_summary.md](dataset_summary.md)。

## 按顺序

1. 用真实时间戳构建 100 Hz rawslot（±5 ms）；在观测支持范围内线性插值，窗内或边界支持间隔大于 100 ms 则拒绝。
2. 二阶 Butterworth 0.7–3.5 Hz 双向带通，odd padding 两侧各 300 点。尝试正反方向，按 peak 序列选方向（peak_train）。
3. QPPGfast 找 pulse onset 和 peak；在两者之间取最大上升斜率位置，斜率定位失败时 Earring 回退 peak，Ring/Watch 回退 onset。
4. 相邻位置求 IBI，保留 300–2000 ms；用 0.20 阈值校正伪差，计算 RMSSD 和样本标准差 SDNN。历史评估对筛选后的间期序列做相邻差分。
5. 与同期 ECG 的校正后 RMSSD/SDNN 对比。没有额外 motion gate 或检测后强 PPG QC。

## 安装与单窗口运行

```sh
python -m pip install -e .
python -m hrv.slope_baseline.predict \
  --ppg-npz /path/to/P1_Earring_raw.npz \
  --start-ms 1771688430000 \
  --device Earring --channel ppg_green
```

NPZ 使用一维 `timestamp`（Unix 毫秒）、`ppg_green`、`ppg_ir` 原始数组；换成实际参与者和窗口起点。原始 Multisite-PPG 源版本为 `126068a2b550a935d3503d15169f79c3dd02c368`。输出 JSON 包含 `rmssd_ms`、`sdnn_ms`、`status`、搏动数和回退数。`input_rejected`/`too_few_ibi` 表示没有可评分预测。Python 中可调用 `hrv.slope_baseline.predict.predict(timestamps_ms, values, start_ms, device)`。

## 已完成评估

2026-11-24 的全量研究评估，以 v4.6 的 18,131 个候选窗为起点；ECG 末端边界处理候选产生 12,766 个合格窗。下表 coverage = 同时有有限 PPG 与 ECG RMSSD、SDNN 的窗数 N / 12,766。MAE 和 Pearson r 均在同一 N 个配对窗上计算。窗口之间有重叠。评估非盲。

| 设备 | 通道 | N / 合格 ECG | Coverage | RMSSD MAE (ms) | RMSSD r | SDNN MAE (ms) | SDNN r |
|---|---|---:|---:|---:|---:|---:|---:|
| Earring | Green | 10127 / 12766 | 79.33% | 14.78 | 0.561 | 5.72 | 0.866 |
| Earring | IR | 9749 / 12766 | 76.37% | 23.94 | 0.274 | 22.23 | 0.458 |
| Ring | Green | 9913 / 12766 | 77.65% | 31.87 | 0.290 | 38.96 | 0.406 |
| Ring | IR | 9913 / 12766 | 77.65% | 43.02 | 0.153 | 62.75 | 0.304 |
| Watch | Green | 11466 / 12766 | 89.82% | 50.80 | 0.087 | 65.19 | 0.220 |
| Watch | IR | 11467 / 12766 | 89.82% | 55.37 | 0.044 | 81.65 | 0.152 |

完整精度见 [scores.csv](scores.csv)。这张表的 ECG 末端候选相对发布版更改了 103 个窗口的峰序列，其中 1 个窗不再合格。发布版 v4.6 本身有 12,767 个 ECG 合格窗；直接使用发布版标签进行评估会得到不同的分母和数值。

单窗口 PPG 入口可独立运行。用于上述评估的 ECG 末端规则保存在 [`ecg_boundary.py`](../../src/hrv/slope_baseline/ecg_boundary.py)；它需要原始 ECG、仓库的已复核配置和原始 v4.6 逐窗峰/QC 记录。完整全人群重算还需要这些输入和批量调度；本仓库不包含研究数据或一个完整的全量重算入口。v4.6 NPZ 不包含原始 ECG 波形。发布数据及字段说明：[HF v4.6](https://huggingface.co/datasets/snowballlab/HRV/tree/main/synced_3device_rawaligned_training_v4_6_stride30_rawslots_compact_20261124)。

旧的 `hrv.v46.baseline` 使用 segment250 与 peak/foot 定位，留作历史对照；本文冻结方法使用 strict 100 ms 整窗输入，两者不可混为同一流程。
