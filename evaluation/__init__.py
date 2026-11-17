"""步骤 7：标签一致性评估——生成视频之后，CARLA 的真值标签还成立吗？

思路：用一个只在真实照片（COCO）上训练过的 2D 检测器当"旁观者"，逐帧检查真值说有东西的地方
它还能不能找到（存活率），以及它有没有找到真值里没有的东西（幻觉）。检测器自己也会错，
所以同一个检测器在送进 Cosmos 的 CARLA 原视频上也跑一遍作为对照，归因于生成的是两者之差。

模块分工（纯计算与 I/O 分开，纯计算部分不需要 GPU、CARLA 服务器或 torch）：
- metrics.py：IoU、逐帧配对、AP、分桶存活率、幻觉计数、按视频的 bootstrap 置信区间（纯 NumPy）
- gt.py：读一个 Cosmos job 对应的数据帧标签，转成评估用的真值框（可见框、类别归并、忽略规则）
- detections.py：检测结果 JSONL 的格式定义、读取与校验，COCO 类别到评估类别的映射
- inputs.py：检测文件 ↔ Cosmos job 的对应规则（07_eval_labels.py 与 07_legacy_crosscheck.py 共用）
- evaluate.py：一段视频的全部指标、按组汇总（附同场景 CARLA 对照）、生成视频与原视频的逐帧配对比较（纯计算）
- report.py：CSV、summary.md、存活率图、失败样例拼图（I/O 与画图）
检测器推理在云端跑（cloud/detect_videos.py），结果以 JSONL 回到本机；命令行入口是 scripts/07_eval_labels.py。
"""
