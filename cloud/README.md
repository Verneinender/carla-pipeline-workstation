# 在 AutoDL 上跑 Cosmos Transfer2.5 零样本推理

> **以下未在云端验证。** 本目录的脚本和数字来自阅读官方仓库
> [nvidia-cosmos/cosmos-transfer2.5](https://github.com/nvidia-cosmos/cosmos-transfer2.5)（提交 `2ff49d07`）的代码和文档，
> 以及 Hugging Face 上的文件大小；命令行参数名、下载量、耗时都要在第一次开机时核对。

目标：把本仓库采集的 CARLA 场景（93 帧窗口的控制视频）交给 Cosmos Transfer2.5，生成晴天 / 大雨 / 夜间三种外观，
再拿回本地，在步骤 7 里检查"生成之后标签还成不成立"。生成视频的第 k 帧对应数据帧 `job.json` 里的 `data_frames[k]`。

## 文件

| 文件 | 在哪里跑 | 做什么 |
|---|---|---|
| `scripts/06_make_cosmos_jobs.py` | 本地 | 选窗口、导出控制视频、写 spec 和 `job.json`，打包成 `.tar` |
| `cloud/setup_autodl.sh` | 云端 | 检查 GPU / 驱动 / 磁盘，装 uv 和官方环境，预下载权重，自检 |
| `cloud/run_jobs.py` | 云端 | 逐个 spec 调官方推理，记录耗时、峰值显存，用 ffprobe 比较输入输出的帧数 / 分辨率 / fps |

## 事先准备（不花钱）

1. Hugging Face 账号，建一个 `Read` 权限的 access token。
2. 在下面两个页面登录并点同意 NVIDIA Open Model License（gated 仓库，自动批准）：
   - https://huggingface.co/nvidia/Cosmos-Transfer2.5-2B （控制分支权重）
   - https://huggingface.co/nvidia/Cosmos-Predict2.5-2B （视频 tokenizer `tokenizer.pth`）

   文本编码器 `nvidia/Cosmos-Reason1-7B` 不是 gated。安全护栏（`nvidia/Cosmos-Guardrail1`、`Qwen/Qwen3Guard-Gen-0.6B`）
   我们关掉了，不用下载、不用同意许可。
3. 本地生成任务包：

   ```bash
   conda run -n carla python scripts/06_make_cosmos_jobs.py --out data/cosmos_jobs/smoke --pack
   ```

   默认 3 个场景（`cut_in_0000`、`lead_brake_0000`、`pedestrian_crossing_0000`）× 3 种变体 × 4 种控制组合
   （`edge`、`depth`、`seg`、`edge_depth_seg`）= 36 个 spec。包大约 44 MB（实测）。

   窗口规则（`job.json` 的 `window.rule`）：以场景参与者**在画面中可见**（`visible_px > 0`）时离自车最近的帧为中心取 93 帧；
   目标全程不可见时退回到所有帧（`rule: closest_any`、`fallback: true`，脚本会打印警告）。
   `window.visible_frames_in_window` 是窗口内目标可见的帧数，步骤 7 用它判断这段有没有评估价值。
   只看窗口、不导出视频：`conda run -n carla python scripts/06_make_cosmos_jobs.py --list --scenes all`。
   默认三个场景的窗口（实测）：cut_in_0000 [0, 92]、lead_brake_0000 [93, 185]、pedestrian_crossing_0000 [73, 165]，
   窗口内目标都是 93/93 帧可见。

## 开机到拿回结果

### 1. 租实例、上传任务包

- AutoDL 选 RTX PRO 6000（96 GB），镜像选 Ubuntu 22.04 及以上（官方要求 glibc ≥ 2.35）、驱动 ≥ 570.124.06。
  PyTorch 版本无所谓，官方环境用 uv 自己装。
- 数据盘至少留 60 GB 空闲（权重约 40 GB + Python 环境十几 GB）。系统盘只有 30 GB，所有东西都放 `/root/autodl-tmp`。
- **省钱：先用"无卡模式"开机**做第 2 步（装环境、下权重都不需要 GPU），做完关机，再用有卡模式开机做第 3 步之后。
- 上传（端口和主机名从 AutoDL 控制台的 SSH 登录指令里抄）：

  ```bash
  scp -P <端口> data/cosmos_jobs/smoke.tar cloud/setup_autodl.sh cloud/run_jobs.py root@<主机>:/root/autodl-tmp/
  ssh -p <端口> root@<主机>
  cd /root/autodl-tmp && mkdir -p jobs && tar xf smoke.tar -C jobs     # 得到 /root/autodl-tmp/jobs/smoke/
  ```

### 2. 装环境、下载权重（无卡模式可做）

```bash
cd /root/autodl-tmp
read -rs HF_TOKEN && export HF_TOKEN          # 粘贴 token 回车；不显示、不写进文件
NO_GPU=1 CUDA_EXTRA=cu128 bash setup_autodl.sh  # 无卡模式；有卡模式下直接 bash setup_autodl.sh
```

脚本可以重复运行，已完成的步骤会跳过。它做的事：

| 步骤 | 内容 | 预计耗时（未实测） |
|---|---|---|
| 1 | `nvidia-smi` 查驱动 ≥ 570.124.06、显存 ≥ 70 GB（无卡模式跳过） | 秒 |
| 2 | 数据盘剩余 ≥ 60 GB（已下载的权重算回去） | 秒 |
| 3 | apt 装 ffmpeg / libx11-dev；装 uv 到数据盘 | 1–3 分钟 |
| 4 | 克隆官方仓库并固定到提交 `2ff49d07`；`uv python install`（3.13）；`uv sync --locked --extra=<cu128 或 cu130>` | 10–30 分钟（PyTorch + CUDA 库几个 GB） |
| 5 | 检查 `HF_TOKEN` 有效、两个 gated 仓库已授权 | 秒 |
| 6 | 用官方的下载函数按 UUID 预下载权重（见下表） | 约 40 GB，按 20–100 MB/s 算 7–35 分钟 |
| 7 | 自检：`import torch`、CUDA 版本、GPU 名、`torch.cuda.is_available()`、一次 bf16 矩阵乘、导入 flash_attn 等（不加载模型） | 秒 |

CUDA 变体：驱动 ≥ 580 时默认 `cu130`（PyTorch 2.9 + CUDA 13.0，与官方给 Blackwell 的 Docker 镜像同代），
否则 `cu128`（PyTorch 2.7 + CUDA 12.8，官方默认）。自检若报 `no kernel image is available`，
`rm -rf /root/autodl-tmp/cosmos/cosmos-transfer2.5/.venv` 后换另一个 `CUDA_EXTRA` 重跑。

网络：脚本会 `source /etc/network_turbo`（AutoDL 的 GitHub / Hugging Face 加速）。如果 `uv sync` 下载 PyPI 包反而变慢，
`unset http_proxy https_proxy` 后重跑脚本。

预下载的权重（大小来自 Hugging Face API，按官方注册表里的 revision 下载）：

| 内容 | 仓库 / 文件 | 大小 |
|---|---|---|
| edge / depth / seg 控制分支 | `nvidia/Cosmos-Transfer2.5-2B` `general/<控制>/<uuid>_ema_bf16.pt` | 各 5.5 GB |
| vis（blur）控制分支 | 同上 `general/blur/...` | 5.5 GB（多控制会加载全部四个分支，所以也要下） |
| 文本编码器 + tokenizer | `nvidia/Cosmos-Reason1-7B`（整仓库） | 16.6 GB |
| 视频 tokenizer（Wan2.1 VAE） | `nvidia/Cosmos-Predict2.5-2B` `tokenizer.pth` | 0.5 GB |
| 合计 | | 约 39 GB |
| 可选：edge/distilled | `distilled/general/edge/...`（`PREFETCH_DISTILLED=1`） | 4.7 GB |

`general/<控制>/` 下各有两个文件（一新一旧，合起来约 10.2 GB），官方只用其中一个，所以不要整个目录下载。

### 3. 跑推理（有卡模式）

每个新终端先：

```bash
source /root/autodl-tmp/cosmos/cosmos_env.sh
read -rs HF_TOKEN && export HF_TOKEN
cd /root/autodl-tmp
```

建议分阶段，先用最便宜的方式验证整条链路，再决定要不要全跑：

```bash
# A. 一个 spec，验证环境、帧数对应（看输出里"帧/尺寸/fps 一致：True"）
python3 run_jobs.py jobs/smoke --only cut_in_0000__clear_noon__edge
# B. distilled edge 跑全部 9 个任务（4 步采样，快约 8 倍）；需要 PREFETCH_DISTILLED=1 下过权重
python3 run_jobs.py jobs/smoke --model edge/distilled --only __edge
# C. 基础模型：按组合分批
python3 run_jobs.py jobs/smoke --only __clear_noon__seg __night__seg
python3 run_jobs.py jobs/smoke                       # 全部；已有输出的会跳过
```

- 输出：`jobs/smoke/<场景>__<变体>/outputs/<组合>[__<模型>]/<name>.mp4`，同目录下有官方日志和 `run_jobs.log`。
- 结果：`jobs/smoke/results.jsonl`，每个 spec 一行：`wall_s`、`vram_peak_mib`（整卡，`vram_baseline_mib` 是启动前的基线）、
  `returncode`、`video_check`（输入 `rgb.mp4` 与输出的帧数 / 宽高 / fps 是否一致）。
- `--disable-guardrails` 总是带上：护栏要多下约 8 GB，而且视频护栏会对人脸做模糊后处理，改写生成帧。
- distilled 模型要 `COSMOS_EXPERIMENTAL_CHECKPOINTS=1`（官方 `config.py` 只在这时注册 `edge/distilled`），`run_jobs.py` 会自动设置，
  并加 `--num-steps 4`。

### 4. 拿回结果、关机

```bash
# 云端：只打包输出和记录（控制视频本地本来就有）
cd /root/autodl-tmp/jobs && tar cf smoke_outputs.tar smoke/*/outputs smoke/results.jsonl
# 本地：
scp -P <端口> root@<主机>:/root/autodl-tmp/jobs/smoke_outputs.tar data/cosmos_jobs/
tar xf data/cosmos_jobs/smoke_outputs.tar -C data/cosmos_jobs/
```

拿回后立刻在 AutoDL 控制台关机（按时计费）。数据盘会保留，下次开机不用重新下载权重；不再需要时释放实例。

## 耗时与花费估算（依据）

官方 `docs/inference.md` 的数字（单卡、720p、93 帧一个 chunk、关闭护栏）：

| 模型 | RTX PRO 6000 Blackwell SE | H100 NVL | 来源 |
|---|---|---|---|
| edge 基础模型，扩散时间 | 605.7 秒 | 502.6 秒 | Edge 表 |
| edge distilled，扩散时间 | 78.5 秒 | 64.5 秒 | Edge 表 |
| seg 基础模型，生成时间 | 未给 | 445.5 秒 | Segmentation 表 |

推算（未实测）：

- 我们的输入正好 93 帧 = 一个 chunk，每个 spec 一次生成。基础模型单控制约 10 分钟扩散 + 每次进程启动加载模型
  （7B 文本编码器 + 2B 模型，估计 2–5 分钟）≈ 每个 spec 12–15 分钟。
- 多控制同时跑四个控制分支，估计比单控制慢 1.5–2 倍（官方没给数字）。
- 默认 36 个 spec：27 个单控制 × 约 13 分钟 + 9 个多控制 × 约 22 分钟 ≈ 9 小时。distilled edge 9 个 ≈ 9 × 4 分钟 ≈ 0.6 小时。
- 花费 = 小时数 × 实例单价（以 AutoDL 下单页面为准）。建议先做阶段 A、B（约 1 小时），看过画质和 `results.jsonl` 再决定跑多少。
- 显存：官方说 2B 模型单卡需要 65.4 GB，96 GB 的卡够用；实际峰值看 `vram_peak_mib`。

## 读代码得到的、需要在云端核对的事

| 结论 | 依据（官方仓库） | 怎么核对 |
|---|---|---|
| 输出帧数 = 输入帧数，不重采样到 16 fps | `inference_pipeline.py` 末尾把结果裁回 `num_total_frames`；fps 读自输入视频元数据（`utils.py` 的 `int(meta_data.get("fps"))`）并原样写回 | `results.jsonl` 的 `video_check` |
| 推理在 1280×704 上进行，输出缩回 1280×720 | `VIDEO_RES_SIZE_INFO["720"]["16,9"] = (1280, 704)`；`keep_input_resolution` 默认 True，用 Lanczos 缩回输入尺寸 | `video_check.size_match` |
| spec 的相对路径以 spec 所在目录为准 | `config.py` 的 `_from_file` 先 `os.chdir(path.parent)` 再校验 | 阶段 A 能找到文件即可 |
| 命令行参数 `--disable-guardrails`、`--model`、`--num-steps` | `config.py` 的 `SetupArguments` / `InferenceOverrides` 字段名，经 tyro 转成连字符 | `python examples/inference.py --help` |
| 20 fps 的数据被当成训练时的 16 fps 看 | 模型条件里的 fps 是 16–32 的随机数（`_get_data_batch_input`），不读输入 fps | 看生成视频的运动是否自然 |
