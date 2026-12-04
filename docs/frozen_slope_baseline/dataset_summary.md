# 数据集生成流程：从 Multisite raw data 到 v4.6

更新：2026-12-04。项目用三个可穿戴设备的 PPG 估计心率变异性，并用同步的 Polar ECG 计算参考值。当前冻结数据为 **v4.6 independent segment250**，见 [Hugging Face 数据集](https://huggingface.co/datasets/snowballlab/HRV/tree/main/synced_3device_rawaligned_training_v4_6_stride30_rawslots_compact_20261124)。

## 按执行顺序

1. **读取原始数据。** 从固定版本的 Multisite-PPG raw data 读取每位参与者的 Earring、Ring、Watch PPG（green 和 IR）及加速度，以及 Polar ECG；按原始时间戳对齐。重建使用的源版本为 `126068a2b550a935d3503d15169f79c3dd02c368`。
2. **生成共同窗口。** 在设备与 ECG 的共同时间范围内，以 **300 秒窗口、30 秒步长**切窗。要求设备在窗口两端的时间偏差不超过 2 秒；在 100 Hz 网格上，三设备六通道原始采样槽位覆盖率均至少 90%，才保留为候选窗口。相邻窗口互相重叠。
3. **整理 PPG 原始采样。** 将真实观测分配到相邻的 100 Hz 槽位（容差 ±5 ms），记录真实时间、数值和 mask；处理时间戳冲突、平坦或饱和等源数据异常。`rawslot` 保存的 PPG 没有做频率滤波。
4. **建立 PPG 分段与支持范围。** 对不超过 250 ms 的受支持缺口做有界插值；更长缺口分段，在新段边界预留 3 秒保护区。为 baseline 和模型分别保存可用性、保留 mask 和分段计划。使用这些分段计划的模型或分析需要按段处理。当前冻结 baseline 采用独立的 100 ms 整窗输入规则，详见 baseline summary。
5. **从 ECG 生成参考标签。** 按冻结的源信号方向和人工复核记录处理 ECG，进行源数据与样本数检查；使用 NeuroKit 的 Rodrigues2021 检测 R 峰，再在原波形的 ±50 ms 内定位局部 QRS 极值。结合边界上下文保护及已确认的人工修正/排除，计算 RR、校正后的 NN 代理序列，以及 RMSSD 和 SDNN。
6. **保存和验证。** ECG 通过质量检查且校正后 RMSSD、SDNN 都有限的窗口可用于训练或评估；未通过的候选窗仍保留，供追踪原因。每人保存一个 NPZ，并核验窗口、标签及文件内容。

## 当前数据与使用入口

- 20 位参与者文件，**18,131 个候选窗**；其中 **12,767 个 ECG 合格窗**，来自 18 人。P6 和 P16 没有通过当前 ECG 规则的窗口。
- 训练/评估筛选：`ecg_label_qc_pass & isfinite(ecg_rmssd_corrected_ms) & isfinite(ecg_sdnn_corrected_ms)`。主标签是校正后的 NN 代理 RMSSD 和 SDNN。
- 设备轴顺序为 Earring、Ring、Watch；通道轴顺序为 green、IR。发布文件包含 PPG、分段计划、ECG 峰和标签，**不包含完整原始 ECG 波形**。
- 使用数据时读取对应的 `ppg_segments_json` 和 retained mask，避免跨长缺口处理。具体字段见 [v4.6 字段说明](https://huggingface.co/datasets/snowballlab/HRV/blob/main/synced_3device_rawaligned_training_v4_6_stride30_rawslots_compact_20261124/FIELD_DICTIONARY.md)。当前冻结 baseline 的结果使用单独的 ECG 末端边界评估版本（12,766 合格窗），方法和成绩见 [baseline summary](README.md)。

## 附录：主要版本变化

- 早期 rawslot v1：建立 5 分钟、30 秒步长的原始对齐 PPG 数据，ECG 使用 Pan–Tompkins 流程。
- 2026-10：ECG 参考改为方向处理、Rodrigues 检测、局部定位和上下文保护；随后扩展参与者并整理为 v4.5。
- 2026-11-24：从原始数据独立重建并发布 v4.6，加入 segment250 PPG 计划，并重新执行严格 ECG 样本数检查。v4.5 的 13,084 个合格窗和 v4.6 的 12,767 个使用不同资格集合；其中 P16 的 317 窗因样本数门槛变化被排除。

来源：[v4.6 发布说明](https://huggingface.co/datasets/snowballlab/HRV/tree/main/synced_3device_rawaligned_training_v4_6_stride30_rawslots_compact_20261124)、[生成代码](../../src/hrv/v46/generate.py)。
