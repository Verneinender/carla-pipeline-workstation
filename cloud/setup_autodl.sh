#!/usr/bin/env bash
# 在 AutoDL 容器实例上准备 NVIDIA Cosmos Transfer2.5 的推理环境（路线图步骤 6）。
#
# 面向的环境：root 用户、没有 Docker、系统盘 / 只有 30 GB、数据盘 /root/autodl-tmp、
# 一块 RTX PRO 6000 Blackwell 96 GB。
#
# 用法（HF_TOKEN 只放在环境变量里，本脚本不把它写进任何文件，也不打印）：
#     read -rs HF_TOKEN && export HF_TOKEN       # 粘贴 token 后回车，屏幕上不显示
#     bash setup_autodl.sh
#
# 可以重复运行：已完成的步骤会跳过（uv 已装、仓库已在指定提交、权重已在缓存里）。
# 可调的环境变量（都有默认值）：
#     COSMOS_REF          官方仓库的提交（默认是本脚本编写时读过的那个提交）
#     CUDA_EXTRA          cu128 或 cu130；默认按驱动版本自动选（见第 4 步）
#     PREFETCH            预下载哪些控制的权重，默认 "edge depth seg vis"（多控制会加载全部四个，见第 6 步）
#     PREFETCH_DISTILLED  设为 1 时额外下载 edge/distilled（约 4.7 GB）
#     REQUIRED_FREE_GB    数据盘最少剩余空间，默认 60（预计下载约 40 GB + 余量 20 GB）
#     NO_GPU              设为 1 时跳过 GPU 检查和 GPU 自检，用于 AutoDL 的"无卡模式"开机：
#                         装环境、下载权重都不需要 GPU，在无卡模式下做按低价计费；此时 CUDA_EXTRA 必须显式给出
#                         （没有驱动可以用来自动判断）。之后换回有卡模式再不带 NO_GPU 跑一次，只会做检查和自检。
#
# 以下未在云端验证。

set -euo pipefail

# ---------------------------------------------------------------------------
# 0. 路径与常量：所有大文件都放数据盘
# ---------------------------------------------------------------------------
# 系统盘只有 30 GB，而 Python 环境（PyTorch + CUDA 库）十几 GB、权重约 40 GB，
# 放在默认位置（~/.cache、~/.local）会把系统盘写满，所以缓存、仓库、.venv 全部放到 /root/autodl-tmp。
# DATA_DIR 可覆盖：在 Colab 上没有 /root/autodl-tmp，用 DATA_DIR=/content/cosmos_data 指到运行时的本地盘。
DATA=${DATA_DIR:-/root/autodl-tmp}
WORK="$DATA/cosmos"
REPO="$WORK/cosmos-transfer2.5"
ENV_FILE="$WORK/cosmos_env.sh"
COSMOS_URL=https://github.com/nvidia-cosmos/cosmos-transfer2.5
COSMOS_REF="${COSMOS_REF:-2ff49d0717af02057ae79bc75c00fbff9da1b4e7}"
MIN_DRIVER=570.124.06          # 官方 docs/setup.md 的要求（CUDA 12.8.1）
MIN_VRAM_MIB=70000             # 官方 docs/inference.md：单卡推理需要 65.4 GB
REQUIRED_FREE_GB="${REQUIRED_FREE_GB:-60}"
PREFETCH="${PREFETCH:-edge depth seg vis}"
PREFETCH_DISTILLED="${PREFETCH_DISTILLED:-0}"
NO_GPU="${NO_GPU:-0}"

say()  { echo -e "\n==== $* ===="; }
fail() { echo -e "\n[失败] $*" >&2; exit 1; }
trap 'echo "[失败] 第 $LINENO 行的命令出错（见上面的输出）。修好后重新运行本脚本即可，已完成的步骤会跳过。" >&2' ERR

[ "$(id -u)" -eq 0 ] || fail "请用 root 运行（AutoDL 容器默认就是 root）"
# 用 DATA_DIR 显式指定的目录（例如 Colab 的 /content/cosmos_data）不存在就建：它只是普通目录。
# 默认的 /root/autodl-tmp 是 AutoDL 的数据盘挂载点，不存在说明实例不对，自己建一个会把东西写到 30 GB 的系统盘上，所以只报错。
# （Colab 上第一次无人值守运行就因为没建这个目录在第 1 秒退出。）
if [ -n "${DATA_DIR:-}" ]; then mkdir -p "$DATA"; fi
[ -d "$DATA" ] || fail "没有数据盘 $DATA：本脚本假设 AutoDL 的数据盘挂在这里（其他平台用 DATA_DIR 指定目录）"
mkdir -p "$WORK"

# 写一个环境文件，以后每个新终端 `source` 它即可（run_jobs.py 也依赖这些变量）。不含 HF_TOKEN。
cat > "$ENV_FILE" <<EOF
# 由 setup_autodl.sh 生成。用法：source $ENV_FILE
export HF_HOME=$DATA/hf_home                 # Hugging Face 权重缓存
export UV_CACHE_DIR=$DATA/uv_cache           # uv 下载的 wheel 缓存
export UV_PYTHON_INSTALL_DIR=$DATA/uv_python # uv 管理的 Python 解释器
export UV_TOOL_DIR=$DATA/uv_tools            # uvx 临时装的工具（官方用 uvx 调 hf CLI 下载权重）
export UV_LINK_MODE=copy                     # 缓存和 .venv 可能不在同一文件系统，硬链接会失败
export PIP_CACHE_DIR=$DATA/pip_cache
export TMPDIR=$DATA/tmp                      # 系统盘小，临时文件也挪走
export COSMOS_REPO=$REPO
export PATH=$DATA/uv_bin:\$PATH
EOF
# shellcheck source=/dev/null
source "$ENV_FILE"
mkdir -p "$HF_HOME" "$UV_CACHE_DIR" "$UV_PYTHON_INSTALL_DIR" "$UV_TOOL_DIR" "$PIP_CACHE_DIR" "$TMPDIR" "$DATA/uv_bin"

# AutoDL 的学术加速：给 GitHub / Hugging Face 走代理。没有这个文件就跳过（不是所有区域都有）。
if [ -f /etc/network_turbo ]; then
    # 它不是为 set -u 写的，引用未定义变量会让本脚本退出，所以临时关掉 -u
    set +u
    # shellcheck source=/dev/null
    source /etc/network_turbo || echo "（network_turbo 启用失败，继续用直连）"
    set -u
fi

# ---------------------------------------------------------------------------
# 1. GPU 与驱动
# ---------------------------------------------------------------------------
say "1/7 检查 GPU 与驱动"
if [ "$NO_GPU" = 1 ]; then
    echo "NO_GPU=1：跳过（无卡模式）"
    [ -n "${CUDA_EXTRA:-}" ] || fail "无卡模式下没有驱动可以判断 CUDA 版本，请显式设置 CUDA_EXTRA=cu128 或 cu130"
    DRIVER=unknown
else
    command -v nvidia-smi >/dev/null || fail "没有 nvidia-smi：这台实例看起来没有 GPU 或没有驱动"
    DRIVER=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -n1 | tr -d ' ')
    GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1)
    VRAM_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n1 | tr -d ' ')
    echo "GPU：$GPU_NAME，显存 ${VRAM_MIB} MiB，驱动 $DRIVER"
    # sort -V 做版本号比较：最小的那个若不是 MIN_DRIVER，说明当前驱动更旧
    if [ "$(printf '%s\n%s\n' "$MIN_DRIVER" "$DRIVER" | sort -V | head -n1)" != "$MIN_DRIVER" ]; then
        fail "驱动 $DRIVER 低于官方要求的 $MIN_DRIVER（CUDA 12.8）。换一个驱动更新的实例/镜像。"
    fi
    [ "$VRAM_MIB" -ge "$MIN_VRAM_MIB" ] || fail "显存 ${VRAM_MIB} MiB < ${MIN_VRAM_MIB} MiB：官方单卡推理需要 65.4 GB"
fi

# ---------------------------------------------------------------------------
# 2. 磁盘空间
# ---------------------------------------------------------------------------
say "2/7 检查数据盘空间"
FREE_GB=$(df -BG --output=avail "$DATA" | tail -n1 | tr -dc '0-9')
# 重复运行时，已下载的权重已经占了空间；把它算回去，免得第二次运行误报空间不足
HAVE_GB=$(du -s -BG "$HF_HOME" 2>/dev/null | cut -f1 | tr -dc '0-9'); HAVE_GB=${HAVE_GB:-0}
NEED_GB=$(( REQUIRED_FREE_GB > HAVE_GB ? REQUIRED_FREE_GB - HAVE_GB : 0 ))
echo "数据盘剩余 ${FREE_GB} GB；权重缓存已有 ${HAVE_GB} GB；还需要 ${NEED_GB} GB"
[ "$FREE_GB" -ge "$NEED_GB" ] || fail "数据盘剩余 ${FREE_GB} GB 不够（需要 ${NEED_GB} GB）。在 AutoDL 控制台扩容数据盘后重试。"
SYS_FREE_GB=$(df -BG --output=avail / | tail -n1 | tr -dc '0-9')
[ "$SYS_FREE_GB" -ge 5 ] || echo "警告：系统盘只剩 ${SYS_FREE_GB} GB，apt 安装可能失败"

# ---------------------------------------------------------------------------
# 3. 系统依赖与 uv
# ---------------------------------------------------------------------------
say "3/7 系统依赖（ffmpeg）与 uv"
# ffmpeg：官方读写视频要用；run_jobs.py 用其中的 ffprobe 检查输出的帧数和分辨率。
# libx11-dev：官方 docs/setup.md 列出的系统依赖。
if ! command -v ffprobe >/dev/null || ! dpkg -s libx11-dev >/dev/null 2>&1 || ! command -v git >/dev/null; then
    apt-get update || fail "apt-get update 失败：检查网络"
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends curl ffmpeg git libx11-dev \
        || fail "apt 安装 ffmpeg / libx11-dev 失败"
else
    echo "ffmpeg、git、libx11-dev 已安装，跳过"
fi
if ! command -v uv >/dev/null; then
    # 装到数据盘上的 uv_bin，并且不改 ~/.bashrc（PATH 由环境文件负责）
    curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$DATA/uv_bin" UV_NO_MODIFY_PATH=1 sh \
        || fail "安装 uv 失败：检查能否访问 astral.sh / GitHub（试试 source /etc/network_turbo）"
fi
echo "uv：$(uv --version)"

# ---------------------------------------------------------------------------
# 4. 官方仓库与 Python 环境
# ---------------------------------------------------------------------------
say "4/7 克隆官方仓库并安装环境"
if [ ! -d "$REPO/.git" ]; then
    # GIT_LFS_SKIP_SMUDGE=1：不下载 assets/ 下的示例视频（LFS 大文件），推理不需要它们
    GIT_LFS_SKIP_SMUDGE=1 git clone "$COSMOS_URL" "$REPO" || fail "克隆 $COSMOS_URL 失败：检查网络 / network_turbo"
fi
if [ "$(git -C "$REPO" rev-parse HEAD)" != "$COSMOS_REF" ]; then
    # 固定到一个提交：spec 的字段、权重的 revision 都是对照这个提交核对的，换版本可能不兼容
    GIT_LFS_SKIP_SMUDGE=1 git -C "$REPO" fetch origin "$COSMOS_REF" || fail "取不到提交 $COSMOS_REF"
    GIT_LFS_SKIP_SMUDGE=1 git -C "$REPO" checkout --detach "$COSMOS_REF" || fail "切换到 $COSMOS_REF 失败"
fi
echo "官方仓库：$REPO @ $(git -C "$REPO" rev-parse --short HEAD)"

# CUDA 版本的选择：
#   cu128 = PyTorch 2.7 + CUDA 12.8，官方 docs/setup.md 的默认，驱动 ≥ 570.124.06 即可。
#   cu130 = PyTorch 2.9 + CUDA 13.0，与官方 Blackwell 镜像（docker/nightly.Dockerfile，基于 NGC pytorch:25.10）
#           同一代的 PyTorch/CUDA，需要驱动 ≥ 580。
# 驱动够新就选 cu130（离官方给 Blackwell 的路径更近），否则 cu128；可用 CUDA_EXTRA 覆盖。
DRIVER_MAJOR=${DRIVER%%.*}
if [ "$NO_GPU" = 1 ]; then DRIVER_MAJOR=0; fi   # 无卡模式：CUDA_EXTRA 已经显式给出，下面的自动选择不会用到它
if [ -z "${CUDA_EXTRA:-}" ]; then
    if [ "$DRIVER_MAJOR" -ge 580 ]; then CUDA_EXTRA=cu130; else CUDA_EXTRA=cu128; fi
fi
case "$CUDA_EXTRA" in cu128|cu130) ;; *) fail "CUDA_EXTRA 只能是 cu128 或 cu130，得到 $CUDA_EXTRA";; esac
if [ "$NO_GPU" != 1 ] && [ "$CUDA_EXTRA" = cu130 ] && [ "$DRIVER_MAJOR" -lt 580 ]; then
    fail "cu130 需要驱动 ≥ 580，当前 $DRIVER。改用 CUDA_EXTRA=cu128。"
fi
echo "CUDA 变体：$CUDA_EXTRA"
cd "$REPO"
# uv 按仓库的 .python-version（3.13）装解释器；已装则跳过
uv python install || fail "uv python install 失败"
# uv sync 本身是幂等的：环境已满足时几秒钟就返回。--locked：严格按 uv.lock，不重新解析版本。
uv sync --locked --extra="$CUDA_EXTRA" || fail "uv sync --extra=$CUDA_EXTRA 失败。若是下载慢/超时，可以先 unset http_proxy https_proxy 再试；若是解析失败，试另一个 CUDA_EXTRA。"
PY="$REPO/.venv/bin/python"

# ---------------------------------------------------------------------------
# 5. Hugging Face 访问
# ---------------------------------------------------------------------------
say "5/7 检查 Hugging Face 访问"
# 不用 `hf auth login`：它会把 token 写进 $HF_HOME/token。huggingface_hub 和 hf CLI 都会直接读环境变量 HF_TOKEN。
[ -n "${HF_TOKEN:-}" ] || fail "没有环境变量 HF_TOKEN。运行 'read -rs HF_TOKEN && export HF_TOKEN' 粘贴 token 后重试。"
# 官方用 uvx 调 hf CLI 下载（checkpoint_db._hf_download，要求 hf >= 1.3.5），这里用同一个工具
HF=(uvx "hf>=1.3.5")
"${HF[@]}" auth whoami >/dev/null || fail "HF_TOKEN 无效（hf auth whoami 失败）"
echo "HF_TOKEN 有效"
# 这几个仓库是 gated：要先在网页上点"同意许可"。下载一个很小的文件来确认已经同意，失败就提示去哪里点。
# 不能用 README.md 来测：gated 仓库的 README 是公开的，没授权也能下载（在 Colab 上实测，检查误报"已授权"）。
# .gitattributes 是仓库内容的一部分，受授权保护。
for repo in nvidia/Cosmos-Transfer2.5-2B nvidia/Cosmos-Predict2.5-2B; do
    "${HF[@]}" download "$repo" .gitattributes --quiet >/dev/null 2>&1 \
        || fail "无法访问 $repo：在 https://huggingface.co/$repo 页面登录并同意 NVIDIA Open Model License 后重试"
done
echo "gated 仓库已获授权"

# ---------------------------------------------------------------------------
# 6. 预下载权重
# ---------------------------------------------------------------------------
say "6/7 预下载权重（已缓存的会跳过）"
# 直接调用官方的下载函数，用官方注册表里的 UUID：仓库、文件名、revision 都和推理时完全一致，缓存一定命中。
#   控制分支（nvidia/Cosmos-Transfer2.5-2B，每个约 5.5 GB）：
#     edge 61f5694b…  depth 626e6618…  seg 5136ef49…  vis(blur) ba2f44f2…
#     多控制 spec 会加载全部四个分支（cosmos_transfer2/inference.py 的 multi-control 分支），所以 vis 也要下。
#   文本编码器 Cosmos-Reason1-7B（约 16.6 GB，同一仓库同时提供 Qwen2.5-VL 的 tokenizer）：cb3e3ffa…、7219c6c7…
#   视频 tokenizer / VAE：nvidia/Cosmos-Predict2.5-2B 的 tokenizer.pth（约 0.5 GB）：685afcaa…
#   edge/distilled（可选，约 4.7 GB）：41f07f13…
declare -A CONTROL_UUID=(
    [edge]=61f5694b-0ad5-4ecd-8ad7-c8545627d125
    [depth]=626e6618-bfcd-4d9a-a077-1409e2ce353f
    [seg]=5136ef49-6d8d-42e8-8abf-7dac722a304a
    [vis]=ba2f44f2-c726-4fe7-949f-597069d9b91c
)
UUIDS=(cb3e3ffa-7b08-4c34-822d-61c7aa31a14f 7219c6c7-f878-4137-bbdb-76842ea85e70 685afcaa-4de2-42fe-b7b9-69f7a2dee4d8)
for c in $PREFETCH; do
    [ -n "${CONTROL_UUID[$c]:-}" ] || fail "PREFETCH 里有未知的控制 $c（可选 edge depth seg vis）"
    UUIDS+=("${CONTROL_UUID[$c]}")
done
if [ "$PREFETCH_DISTILLED" = 1 ]; then UUIDS+=(41f07f13-f2e4-4e34-ba4c-86f595acbc20); fi
"$PY" - "${UUIDS[@]}" <<'PY' || fail "权重下载失败（见上面的输出）。网络中断的话直接重跑本脚本，已下完的文件不会重下。"
import sys
# 导入 config 会触发官方的 register_checkpoints()，之后才能按 UUID 查到仓库与 revision
import cosmos_transfer2.config  # noqa: F401
from cosmos_transfer2._src.imaginaire.utils.checkpoint_db import download_checkpoint

for uuid in sys.argv[1:]:
    print(f"[下载] {uuid}", flush=True)
    print(f"       -> {download_checkpoint(uuid)}", flush=True)
PY
du -sh "$HF_HOME"

# ---------------------------------------------------------------------------
# 7. 不加载模型的自检
# ---------------------------------------------------------------------------
say "7/7 自检（不加载模型）"
if [ "$NO_GPU" = 1 ]; then
    "$PY" -c 'import torch; print("torch", torch.__version__, "CUDA", torch.version.cuda)' || fail "import torch 失败"
    echo "NO_GPU=1：跳过 GPU 自检。换回有卡模式后不带 NO_GPU 再运行一次本脚本。"
else
    "$PY" - <<'PY' || fail "自检失败：PyTorch 不能在这块 GPU 上运行。若报 'no kernel image is available'，换另一个 CUDA_EXTRA 重装（rm -rf .venv 后重跑）。"
import torch
print("torch", torch.__version__, "CUDA", torch.version.cuda)
print("cuda available:", torch.cuda.is_available())
assert torch.cuda.is_available(), "torch.cuda.is_available() 为 False"
cap = torch.cuda.get_device_capability(0)
print("GPU:", torch.cuda.get_device_name(0), "compute capability", cap)
print("编译进 PyTorch 的架构:", torch.cuda.get_arch_list())
# 真的在 GPU 上算一次：架构不被支持时这里会报 "no kernel image is available"，比只看 is_available 可靠
x = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16)
print("bf16 matmul ok:", float((x @ x).float().abs().mean()) > 0)
for mod in ("flash_attn", "transformer_engine", "natten", "cosmos_transfer2.config"):
    try:
        __import__(mod)
        print("import", mod, "ok")
    except Exception as e:  # 只报告，不终止：推理时未必用到每一个
        print("import", mod, "失败:", repr(e)[:200])
PY
fi

trap - ERR
say "完成"
echo "以后每个新终端先运行：source $ENV_FILE && read -rs HF_TOKEN && export HF_TOKEN"
echo "然后：python3 run_jobs.py <任务目录>（见 cloud/README.md）"
