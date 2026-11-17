"""evaluation/inputs.py 的单元测试：检测文件头 ↔ job.json 的对应规则。不读真实数据、不需要服务器。

用 tmp_path 造几个最小的 job.json（只有 load_job 读的字段），答案一眼可见。
"""
import json

import pytest

from evaluation import inputs as I


def _write_job(root, scene, variant, data_frames, *, width=1280, height=720):
    """<root>/<scene>__<variant>/job.json，字段与 tests/test_gt.py 的假 job 相同。"""
    d = root / f"{scene}__{variant}"
    d.mkdir(parents=True)
    job = {"job_version": 1, "scene": scene, "variant": variant,
           "source": {"path": f"/data/scn/{scene}"},
           "window": {"num_frames": len(data_frames), "target_track_ids": [1]},
           "frames": {"data_frames": list(data_frames)},
           "video": {"width": width, "height": height, "fps": 20.0}}
    (d / "job.json").write_text(json.dumps(job))


def _header(role, scene, job=None, combo=None, frames=3, width=1280, height=720):
    return {"role": role, "scene": scene, "job": job, "combo": combo,
            "frames": frames, "width": width, "height": height}


def test_carla_video_uses_first_variant_and_generated_uses_its_own_job(tmp_path):
    # 同一场景两个变体，窗口相同。按名字排序 s__clear_noon < s__night：carla 原视频取 clear_noon
    _write_job(tmp_path, "s", "night", [10, 11, 12])
    _write_job(tmp_path, "s", "clear_noon", [10, 11, 12])
    (tmp_path / "_controls").mkdir()                 # 不是任务，不该被读到
    jobs = I.load_jobs(str(tmp_path))
    assert sorted(jobs) == ["s__clear_noon", "s__night"]

    carla = _header("carla", "s")
    assert I.job_for_header(carla, jobs, "carla.jsonl").name == "s__clear_noon"
    assert I.video_name(carla) == "carla__s"
    # 生成视频直接用文件头里的任务名，哪怕它排在后面
    gen = _header("generated", "s", job="s__night", combo="edge")
    assert I.job_for_header(gen, jobs, "gen.jsonl").name == "s__night"
    assert I.video_name(gen) == "s__night__edge"


def test_carla_video_rejects_variants_with_different_windows(tmp_path):
    # 两个变体的 data_frames 不同：原视频只可能对应其中一个，不能随便挑
    _write_job(tmp_path, "s", "clear_noon", [10, 11, 12])
    _write_job(tmp_path, "s", "night", [20, 21, 22])
    jobs = I.load_jobs(str(tmp_path))
    with pytest.raises(I.InputError, match="窗口"):
        I.job_for_header(_header("carla", "s"), jobs, "carla.jsonl")
    # 场景不存在、生成视频的任务名不存在，也都报 InputError
    with pytest.raises(I.InputError, match="没有场景"):
        I.job_for_header(_header("carla", "other"), jobs, "x.jsonl")
    with pytest.raises(I.InputError, match="不在任务包里"):
        I.job_for_header(_header("generated", "s", job="s__rain", combo="edge"), jobs, "x.jsonl")


def test_header_must_match_job_frames_and_resolution(tmp_path):
    _write_job(tmp_path, "s", "clear_noon", [10, 11, 12])
    job = I.load_jobs(str(tmp_path))["s__clear_noon"]
    I.check_header_against_job(_header("carla", "s", frames=3), job, "ok.jsonl")       # 一致：不报错
    with pytest.raises(I.InputError, match=r"\(2, 1280, 720\)"):                     # 帧数不符
        I.check_header_against_job(_header("carla", "s", frames=2), job, "short.jsonl")
    with pytest.raises(I.InputError, match="960"):                                   # 分辨率不符（缩放过）
        I.check_header_against_job(_header("carla", "s", width=960, height=540), job, "small.jsonl")


def test_empty_jobs_dir_is_an_error(tmp_path):
    with pytest.raises(I.InputError, match="job.json"):
        I.load_jobs(str(tmp_path))
