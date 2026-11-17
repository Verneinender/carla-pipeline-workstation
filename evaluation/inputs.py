"""步骤 7：检测文件 ↔ Cosmos 任务（job）的对应规则。

一个检测结果 JSONL（格式见 detections.py）只说"我是哪段视频"（文件头的 role、scene、job、combo），
真值要从 job.json 指向的数据帧取（gt.py）。这里定死两者怎么对上：

- 生成视频：文件头的 job 就是任务名。
- CARLA 原视频：不属于某一个变体（同一场景各变体共用 _controls/<场景>/rgb.mp4），取该场景名字排第一的变体，
  并核对各变体的窗口（data_frames）和分辨率完全相同——不同就说明原视频只可能对应其中一个，不能随便挑。
- 文件头的帧数、分辨率必须与 job 一致，不一致就报错，不缩放、不截断：错位的评估比没有评估更糟。
- 结果里的视频名与 data/step7/videos 的命名约定相同：carla__<场景>、<任务名>__<控制组合>。

为什么放在包里而不是脚本里：scripts/07_eval_labels.py（评估）和 scripts/07_legacy_crosscheck.py（与原始
eval_2d.py 交叉校验）都要把检测文件对到真值上，两边必须用同一份规则，否则交叉校验比的可能不是同一批真值。
脚本文件名以数字开头，不能被 import，原先只能用 importlib 按路径加载另一个脚本；放进包里就是普通的 import，
也能直接写单元测试（tests/test_inputs.py）。

出错时抛 InputError（ValueError 的子类），由脚本决定怎么退出；库代码不调用 sys.exit。
"""
from __future__ import annotations

import glob
import os
from typing import Any, Dict

from .evaluate import ROLE_CARLA, ROLE_GENERATED
from .gt import JobInfo, load_job


class InputError(ValueError):
    """检测文件与任务包对不上（找不到 job、窗口不一致、帧数或分辨率不符……）。消息里带检测文件路径。"""


def load_jobs(jobs_dir: str) -> Dict[str, JobInfo]:
    """任务名 → JobInfo。下划线开头的目录（_controls）不是任务，glob 的 */job.json 自然不会匹配到它。"""
    jobs = {}
    for path in sorted(glob.glob(os.path.join(jobs_dir, "*", "job.json"))):
        job = load_job(path)
        jobs[job.name] = job
    if not jobs:
        raise InputError(f"{jobs_dir} 下没有 */job.json")
    return jobs


def job_for_header(header: Dict[str, Any], jobs: Dict[str, JobInfo], det_path: str) -> JobInfo:
    """找出一个检测文件对应的 job。

    - generated：文件头的 job 就是任务名，直接查。
    - carla：原视频按场景共用，没有自己的 job。取该场景的全部变体，核对 data_frames、分辨率完全相同
      （否则说明这些变体的窗口不同，原视频只可能对应其中一个，不能随便挑），然后用名字排第一的那个取真值。
    """
    if header["role"] == ROLE_GENERATED:
        job = jobs.get(header["job"])
        if job is None:
            raise InputError(f"{det_path}：文件头的 job {header['job']!r} 不在任务包里（已有 {sorted(jobs)}）")
        return job
    same_scene = [jobs[name] for name in sorted(jobs) if jobs[name].scene == header["scene"]]
    if not same_scene:
        raise InputError(f"{det_path}：任务包里没有场景 {header['scene']!r} 的任务")
    first = same_scene[0]
    for other in same_scene[1:]:
        if (other.data_frames, other.width, other.height) != (first.data_frames, first.width, first.height):
            raise InputError(f"{det_path}：场景 {header['scene']} 的变体 {first.name} 与 {other.name} 窗口或分辨率不同，"
                             f"不知道原视频对应哪一个")
    return first


def check_header_against_job(header: Dict[str, Any], job: JobInfo, det_path: str) -> None:
    """帧数、分辨率必须与 job 一致。不一致就报错，不缩放、不截断——错位的评估比没有评估更糟。"""
    expected = (len(job.data_frames), job.width, job.height)
    got = (header["frames"], header["width"], header["height"])
    if got != expected:
        raise InputError(f"{det_path}：检测文件 (帧数, 宽, 高) = {got}，job {job.name} 是 {expected}")


def video_name(header: Dict[str, Any]) -> str:
    """结果里的视频名，与 data/step7/videos 的命名约定相同：carla__<场景>、<任务名>__<控制组合>。"""
    if header["role"] == ROLE_CARLA:
        return f"carla__{header['scene']}"
    return f"{header['job']}__{header['combo']}"
