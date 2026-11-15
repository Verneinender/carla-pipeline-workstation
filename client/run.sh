#!/usr/bin/env bash
# run.sh — 一键启动（对齐新 main.py 参数）
# - 固定 RTSP=GStreamer，ffplay 自动播放
# - ROS2 环境与 RMW 声明
# - RViz2 自动加载（可自定义配置）
# - 支持可选参数：--rmw= --route-file= --3d=enable|disable --tracker=enable|disable
#                  --map= --num-vehicles= --width= --height=
set -eo pipefail

#############################################
# 默认配置（可按需修改）
#############################################
RMW_IMPL="rmw_cyclonedds_cpp" #ROS2 foxy 用 rmw_fastrtps_cpp ROS2 humbel 用 rmw_cyclonedds_cpp
ROS2_WS_SETUP="${HOME}/ros2_ws/install/setup.bash"   # 若你有自建工作区，这里会自动 source
PROJ_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_DIR="${PROJ_ROOT}/app"
RVIZ_CFG="${PROJ_ROOT}/tools/rviz/carla_points_boxes.rviz"

# main.py 参数默认值（与新规范一致）
MAP_NAME="Town10HD_Opt"
NUM_VEH=40
WIDTH=960
HEIGHT=540
THREED_MODE="enable"      # --3d enable/disable
TRACKER_MODE="disable"    # --tracker enable/disable
ROUTE_FILE=""             # --route-file <path>（为空则 STREAM 随机，PLAYBACK 读 <out>/meta/route.json）

#############################################
# 解析命令行参数
#############################################
for arg in "$@"; do
  case $arg in
    --rmw=*)             RMW_IMPL="${arg#*=}";;
    --route-file=*)      ROUTE_FILE="${arg#*=}";;
    --3d=*)              THREED_MODE="${arg#*=}";;
    --tracker=*)         TRACKER_MODE="${arg#*=}";;
    --map=*)             MAP_NAME="${arg#*=}";;
    --num-vehicles=*)    NUM_VEH="${arg#*=}";;
    --width=*)           WIDTH="${arg#*=}";;
    --height=*)          HEIGHT="${arg#*=}";;
    --rviz=*)            RVIZ_CFG="${arg#*=}";;
    *)
      echo "[WARN] 未识别参数：$arg"
      ;;
  esac
done

#############################################
# 检测并加载 ROS2 环境
#############################################
detect_ros_distro() {
  for d in humble iron jazzy galactic foxy; do
    if [ -f "/opt/ros/${d}/setup.bash" ]; then
      echo "${d}"; return 0
    fi
  done
  return 1
}

if ! ROS_DISTRO=$(detect_ros_distro); then
  echo "[ERR] 未找到已安装的 ROS 2（尝试 humble/iron/jazzy/galactic/foxy）。"
  exit 1
fi

echo "[ROS2] Using ROS_DISTRO=${ROS_DISTRO}"
# 避免严格模式与 ROS2 setup 变量冲突（如 AMENT_TRACE_SETUP_FILES）
set +u 2>/dev/null || true
# shellcheck disable=SC1090
source "/opt/ros/${ROS_DISTRO}/setup.bash"
set -u 2>/dev/null || true

# 可选：加载你的工作区（如果存在）
if [ -f "${ROS2_WS_SETUP}" ]; then
  echo "[ROS2] source ${ROS2_WS_SETUP}"
  # shellcheck disable=SC1090
  source "${ROS2_WS_SETUP}"
fi

# 声明 RMW
export RMW_IMPLEMENTATION="${RMW_IMPL}"
echo "[ROS2] RMW_IMPLEMENTATION=${RMW_IMPLEMENTATION}"

#############################################
# 检查 ffplay 是否可用（仅提示，不中止）
#############################################
if ! command -v ffplay >/dev/null 2>&1; then
  echo "[WARN] 未找到 ffplay，将无法自动弹窗播放 RTSP。请安装 ffmpeg。"
fi

#############################################
# 启动 RViz2
#############################################
if [ -f "${RVIZ_CFG}" ]; then
  echo "[RVIZ2] Launching RViz2 with ${RVIZ_CFG}"
  rviz2 -d "${RVIZ_CFG}" >/dev/null 2>&1 &
else
  echo "[WARN] RViz 配置未找到：${RVIZ_CFG}，将启动默认界面。"
  rviz2 >/dev/null 2>&1 &
fi
sleep 1

#############################################
# 组装并运行 main.py
#############################################
cd "${APP_DIR}"

CMD=(python3 main.py
  --mode STREAM
  --map "${MAP_NAME}"
  --num-vehicles "${NUM_VEH}"
  --width "${WIDTH}"
  --height "${HEIGHT}"
  --3d "${THREED_MODE}"
  --tracker "${TRACKER_MODE}"
)

# 如果指定了路线文件，STREAM 也会按路线跑
if [ -n "${ROUTE_FILE}" ]; then
  CMD+=(--route-file "${ROUTE_FILE}")
fi

echo "[RUN] ${CMD[*]}"
"${CMD[@]}"

