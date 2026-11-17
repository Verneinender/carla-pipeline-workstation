# CARLA Synthetic Data Pipeline with Verified Ground Truth

A CARLA-based pipeline for generating labelled driving data, built around one requirement: **every label must be checkable against the rendered image.**

The project started as a real-time 2D/3D perception demo (CARLA + ROS 2 + YOLO + OpenPCDet). It is being reworked into a data pipeline whose output can serve as structured input and reference labels for generative world models, so that the question "do the labels still hold after generation?" can be answered with numbers.

> **Status: work in progress.** Exact ground truth, reproducible multi-modal capture, scripted OpenSCENARIO scenarios and control-video export are implemented and validated. The generative part is not done yet. See [Roadmap](#roadmap).

---

## What works today

### Ground truth from simulator state

Labels are computed from actor poses and bounding boxes, not fitted to sensor data. Sensor data is used only for what the simulator state cannot tell: how much of an object is actually visible.

| Label | Source |
|---|---|
| 3D box (right-handed ego frame) | actor pose and bounding-box extent |
| Amodal 2D box | projection of the 8 box corners, with near-plane clipping |
| Visible 2D box, visible pixel count | instance segmentation pixels that belong to the actor |
| Truncation | share of the amodal box outside the image |
| LiDAR point count | semantic LiDAR returns that hit the actor |
| Speed | displacement between consecutive frames |

Six categories, aligned with COCO: car, truck, bus, motorcycle, bicycle, pedestrian.

### Label validation

Measured over 400 frames in Town10HD_Opt with 60 vehicles and 60 pedestrians (`scripts/02_gt_demo.py`, seed 0):

| Check | Result |
|---|---|
| Visible pixels of each object that lie inside its projected 3D box | 100% for all six categories |
| Vehicle or pedestrian pixels that belong to no actor | 0 |
| Vehicle or pedestrian pixels without a label | 0.6%, all from actors beyond the 80 m range limit |
| Median pedestrian speed | 1.43 m/s |

### Reproducible multi-modal capture

One YAML file describes a capture: map, seed, traffic, camera, LiDAR, weather. `scripts/03_capture.py` turns it into a sequence with RGB, depth, instance segmentation, semantic LiDAR, poses and labels per frame. The format is specified in [docs/DATA_FORMAT.md](docs/DATA_FORMAT.md) (in Chinese).

Reproducibility is reported on two levels, because they behave differently. Measured with `scripts/03_compare_runs.py` on 200 frames with 40 vehicles and 40 pedestrians:

| | Same config twice | Clear vs. hard rain | Clear vs. foggy night |
|---|---|---|---|
| Max ego position difference | 0 m | 0 m | 0 m |
| Max object centre difference (3428 pairs) | 0 m | 0 m | 0 m |
| Max difference in visible pixels per object | 0 | 0 | 0 |
| Instance segmentation, identical pixels | 100.00% | 100.00% | 100.00% |
| Semantic segmentation, identical pixels | 99.72% | 99.18% | 99.98% |
| Depth, pixels differing by more than 1 cm | 1.12% | 3.10% | 0.05% |
| RGB, mean absolute difference (0–255) | 0.46 | 35.5 | 111.7 |

- **State is exactly reproducible.** The same seed gives the same trajectory for every actor in every frame.
- **Weather does not change the traffic.** One seed yields the same scene and the same labels under different weather, so appearance can be varied while structure is held fixed.
- **Images are not bit-reproducible.** 82–88% of the differing depth pixels are vegetation: trees sway with the wind, and that animation is not driven by simulation time. The share grows with wind intensity.

Each object carries a `track_id` that is stable across runs, so the same vehicle can be matched between weather variants.

### Scripted scenarios from OpenDRIVE and OpenSCENARIO

Traffic can be random (Traffic Manager) or scripted. Scripted scenarios are generated from Python as OpenSCENARIO 1.0 files and executed with CARLA ScenarioRunner used as a library, so that the capture loop keeps control of the simulation tick.

**OpenDRIVE.** `scenarios/opendrive.py` parses the road network and converts (road, lane, s) to world coordinates. Checked against CARLA's own `get_waypoint_xodr` at 1600 points on all non-junction driving lanes of Town10HD_Opt: maximum position error 0.000026 m, maximum heading error 0.000042°.

**Logical scenarios.** Three, all traffic disturbances in the sense of ISO 34502; perception disturbances are added through the weather of the capture configuration:

| Logical scenario | Parameters |
|---|---|
| `lead_brake` | ego speed, initial gap, brake time, lead deceleration, ego brake gap, ego deceleration |
| `cut_in` | ego speed, speed difference, initial lead, cut-in gap, lane-change distance, final speed, deceleration, ego reaction time |
| `pedestrian_crossing` | ego speed, pedestrian distance, pedestrian speed, trigger distance, ego brake distance, side |

Concrete scenarios are drawn by grid or Latin hypercube sampling, filtered by a kinematic plausibility check, and reported with one- and two-parameter coverage.

**Conformance.** What a scenario file says is not what the simulator does, so every captured scenario is measured and compared with its specification. 16 scenarios sampled by Latin hypercube (`04_generate_scenarios.py all --method lhs -n 8 --seed 0`), all completed, none with a collision, mean and maximum absolute relative deviation:

| Quantity | Mean | Max |
|---|---|---|
| Cruise speeds | 0.1% | 0.2% |
| Initial gap, `lead_brake` | 0.1% | 0.1% |
| Lead and ego deceleration, `lead_brake` | 1.3–1.8% | 3.2% |
| Initial pedestrian distance | 0.9% | 1.5% |
| Pedestrian speed | 4.4% | 5.2% |
| Gap at start of lane change, `cut_in` | 1.8% | 3.4% |
| Predicted event times, `cut_in` | 2.7–4.0% | 7.0% |
| Cut-in vehicle deceleration | 17.6% | 43.2% |
| Lane-change distance (nominal value) | 27.2% | 58.4% |

The last two rows are not fixed. The lane change is ScenarioRunner's implementation: its length relative to the specified one varied between 0.71 and 1.39 over eight calibration runs, so no correction factor is applied and the row is reported as an implementation deviation. The cut-in vehicle brakes harder than specified only when braking follows the lane change directly; the cause is not established.

A first version of the scenarios looked correct at the default parameters and was off by 15–48% on sampled ones. Two causes: distances were specified along the road reference line although the vehicles drive on a lane that is 13% longer on the outside of a curve, and the kinematic prediction treated the curved road as straight. Distances are now arc lengths along the ego lane.

**Reproducibility.** A scenario captured twice, and the same scenario in clear weather, hard rain and at night: ego and object positions differ by 0 m, the scenario status is identical in every frame, visible pixel counts per object are identical.

### Control videos for conditional video generation

Models such as Cosmos Transfer generate video from a text prompt plus control videos that fix the structure: depth fixes the 3D layout, segmentation fixes what is where, edges fix outlines. `scripts/05_export_controls.py` turns a captured sequence into `rgb.mp4`, `depth.mp4`, `semantic.mp4`, `instance.mp4` and `edge.mp4`, with a manifest that maps every video frame to a dataset frame.

The encodings follow the source of CARLA's own exporter (`carla_cosmos_gen.py`), because the Cosmos documentation does not specify them: depth is log-scaled and inverted (near is bright), semantic segmentation uses the CityScapes palette, edges are Canny on the blurred image masked to selected classes. Three things differ on purpose:

- **Frames are never resampled.** The official script resamples to 24 fps, which duplicates or drops frames. Here the frame rate is container metadata only, so video frame k is dataset frame n and every generated frame can be compared with its labels.
- **Instance colours follow `track_id`**, so the same object has the same colour across runs and weather.
- **The data comes from the captured sequence**, not from replaying a recorder log.

**What compression costs.** Control videos are lossy, and for segmentation the colour of a pixel is its class. Decoding the exported videos and comparing with the images before encoding (93 frames, 1280×720):

| | crf 0, yuv444p | crf 0, yuv420p | crf 12, yuv420p (default) | crf 23, yuv420p |
|---|---|---|---|---|
| Size, five videos | 71.0 MB | 45.5 MB | 20.8 MB | 7.5 MB |
| Semantic class recovered, all pixels | 100% | 97.58% | 97.47% | 96.74% |
| ... at class boundaries | 100% | 78.1% | 77.2% | 70.9% |
| ... inside regions | 100% | 100.00% | 100.00% | 99.96% |
| Pedestrian pixels recovered | 100% | 66.4% | 65.0% | 59.6% |
| Edge precision / recall | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 |
| Depth, median relative error at 20–50 m | 1.3% | 2.1% | 2.7% | 4.0% |

The loss comes from chroma subsampling, not from the quality setting: with `yuv420p` four pixels share one colour sample, so class boundaries blur even at crf 0, and thin classes suffer most. The interior of regions is unaffected. Labels are therefore always taken from the dataset, never decoded from a control video. Depth carries about 1.1% error from 8-bit quantisation alone.

**Alignment.** Per exported sequence, the pixels of each object in `instance.mp4` are compared with its visible box in the labels of the mapped frame, and again with the labels five frames later as a control. Pedestrian crossing: 100.0% of pixels inside the box when aligned, 26.2% when shifted.

Templates for Cosmos Transfer2.5 (JSON) and Transfer1 (TOML) are written next to the videos. They have not been run against a model yet.

### Label consistency after generation (first readout)

Cosmos-Transfer2.5-2B, zero-shot on a Colab A100 80 GB, turned one 93-frame cut-in window into three clips that differ only in the controls: the masked edges exported here (`edge`), edges that Cosmos computes from the RGB itself (`edge_auto`), and edges, depth and segmentation together (`edge_depth_seg`). A COCO-trained Faster R-CNN that has never seen CARLA then acts as the observer. An object that it finds in the CARLA video but not at the same place in the generated one has lost its label; a detection without ground truth is a hallucination. `scripts/07_eval_labels.py` reports this per video and per group, always against the CARLA videos of the same scenes, with side-by-side failure mosaics.

| | Cutting car found (score ≥ 0.5, IoU ≥ 0.5) | ... within 10 m | AP50 | AP | New vehicle detections per frame |
|---|---|---|---|---|---|
| CARLA video (reference) | 93 / 93 | 33 / 33 | 1.000 | 0.905 | – |
| `edge_auto` | 93 / 93 | 33 / 33 | 1.000 | 0.871 | 0.35 |
| `edge` | 87 / 93 | 28 / 33 | 0.969 | 0.857 | 0 |
| `edge_depth_seg` | 48 / 93 | 4 / 33 | 0.650 | 0.560 | 0.18 |

`edge_auto` keeps the scene: buildings, sculpture and road survive, and the blue car becomes a grey one. Its new vehicle detections are about 20 px tall, on planters that came out as dark blobs. `edge` keeps the road and the car but replaces the masked-out buildings with a glass façade, and loses the car in the first five frames, where the image border cuts it. `edge_depth_seg` renders the car as a featureless black silhouette: the detector misses it in 45 frames, 27 of them in a row. More controls made the labels worse here, not better.

This is one clip, one prompt and one seed, so these are observations, not estimates; the confidence intervals that the tool computes by resampling videos collapse to points. AP agrees bit for bit with pycocotools and differs from the original `eval_2d.py` by at most 0.009, all of it from interpolation (all-point versus COCO's 101 points; `scripts/07_legacy_crosscheck.py`).

### Findings about CARLA 0.9.16

Each of these was established by experiment, and each one affects label quality:

- **Semantic tags.** 18 is motorcycle and 19 is bicycle.
- **Depth encoding.** Planar depth (distance to the image plane, not to the optical centre), with R as the least significant byte.
- **Instance encoding.** The object id is `G + B·256` and equals the actor id (low 16 bits).
- **Static parked vehicles.** The map contains vehicles that are rendered but are not actors, so they have no queryable pose. They are hidden during capture; otherwise they appear in the image without a label.
- **Pedestrian bounding boxes.** CARLA's walker box is a fixed collision capsule about 0.38 m wide. With that box, limbs extended beyond it for 44% of visible pedestrians. Boxes are now computed from the skeleton in every frame.
- **Pedestrian velocity.** AI-controlled walkers report zero velocity while moving.
- **Determinism needs a fresh process and a fresh world.** With one process per capture and a map reload at the start, 61 actors stayed identical over 300 frames. Reusing the process changed trajectories from frame 5 and separated vehicles by 11.6 m after 15 s, because the Traffic Manager lives in the client and keeps its state. Skipping the map reload separated them by 0.34 m.
- **Repeated map reloads in one client process can crash it.** A segmentation fault occurred on the fifth capture in the same process.
- **Actor ids are not stable across runs.** The server keeps counting after a map reload, so the same vehicle had id 1184 in one run and 1332 in the next. Objects have to be matched by spawn order.
- **Rendering is not deterministic even when the state is.** See the reproducibility table above.
- **Rendering can fail silently.** In one capture, frames 30–59 of the RGB stream turned pink over up to 34% of the image while state, depth and segmentation stayed correct; an identical re-run was clean. It happened with two CARLA servers on one GPU, which may have been the trigger but was not confirmed. Every capture now checks each RGB frame and reports suspect frames in `meta.json` (`scripts/03_check_images.py` scans existing data). The detector is tuned to this one failure pattern: clean data peaks at 0.41% flagged pixels, corrupted frames start at 17.9%.

### Findings about ScenarioRunner 0.9.16

Established by experiment, except where marked as read from the code. Each one silently changes what a scenario does.

- **It reads OpenSCENARIO 1.0 only** and needs `py-trees==0.8.3`.
- **It overwrites the weather.** Without an `EnvironmentAction` it sets all weather parameters to zero. The capture subclasses the scenario so that no weather node is created, and fails if the weather at the end differs from the configuration.
- **`dynamicsDimension="rate"` is read as a duration in seconds.** A specified 4 m/s² produced about 7.8 m/s². Scripted vehicles use `simple_vehicle_control` with `max_deceleration` instead (4.15–4.27 m/s² measured).
- **A `StopTrigger` on the Storyboard is ignored.** Only one inside an `Act` ends the scenario.
- **The scenario ends as soon as all events have finished**, which can be before the stop trigger. Speed actions therefore last for the whole scenario duration.
- **The `delay` of a condition is applied before the condition is evaluated**, not after it becomes true, so it cannot express a reaction time.
- **`LanePosition` offset has the opposite sign** to the standard. The generator always writes 0.
- **A lane change with `dynamicsDimension="time"` crashes the Python client** with a segmentation fault (`waypoint.next(inf)`), leaving the server in synchronous mode; the server crashed shortly afterwards. `AbsoluteTargetLane` raises an exception. Only `RelativeTargetLane` with a distance works.
- **The map name in the scenario file must be the short name** (`Town10HD_Opt`), otherwise ScenarioRunner reloads the world itself.
- **`conditionEdge` is ignored** (read from the code): conditions are level-triggered.
- **Pedestrians do not reach the specified speed above about 1.5 m/s**: 1.8 specified gave 1.71, 1.97 gave 1.88.

### Findings about video encoding

- **Feed ffmpeg `rgb24`, not `bgr24`.** With `bgr24` input a grey ramp came back with a mean error of 2.79 levels and unequal channels at crf 0; with `rgb24` it was 0.49. This alone moved the depth error from about 15% to about 3%.
- **OpenCV ignores the colour-matrix tag.** A video converted and tagged as BT.709 was decoded as BT.601 by `cv2.VideoCapture`. The export uses BT.601 so that OpenCV and ffmpeg agree.
- **CARLA's example class filter does not do what its comment says.** The colour listed for vehicles in `filter_semantic_classes.yaml` matches no class, so vehicles are not in the edge mask; the official example video confirms it. The default here reproduces the effective behaviour.
- **Two CARLA sources disagree on the Terrain colour.** `open3d_lidar.py` has (145, 170, 100), the library has (152, 251, 152). The palette here is the 29 colours found byte for byte in the 0.9.16 client library.

### Findings about detection on CARLA renders

- **Every scripted target is found.** On the three CARLA videos that went into Cosmos, the COCO Faster R-CNN finds the cutting car, the leading car and the pedestrian in all 279 frames at score ≥ 0.5 and IoU ≥ 0.5, including the first frames, where the image border cuts the cutting car. Cars that show only a corner at about 4 m occur in other cut-in scenes and have not been through the detector yet.
- **It takes Town10HD sidewalk props for people.** It reports 1.4–3.9 person detections per frame on those videos, with scores up to 0.96, on thin upright props that the semantic image tags as static. None is a pedestrian. Most of them disappear in the generated clips because the props are redrawn, so a plain count of extra detections would credit the generator. Hallucinations are therefore split by location: new (nothing of that class at that place in the CARLA frame), persistent, and removed. Varying the two thresholds of that split (reference score 0.1–0.5, IoU 0.1–0.5) moves the new vehicle count by at most two; the new person count on `edge_auto` ranges from 59 to 152.

### Known limitations

- Visibility is a pixel count, not an occlusion ratio. A true ratio needs the unoccluded silhouette of each object.
- The amodal box of thin objects is loose: for pedestrians the visible box is about 62% as wide as the amodal one. Use the visible box as the 2D detection reference.
- Two-wheeler boxes include the rider, whereas COCO labels the rider as a separate person.
- The semantic LiDAR is an ideal sensor: no intensity, no noise, no dropped points.
- Scripted scenarios exist only for Town10HD_Opt, whose longest road is 120 m, so every scenario runs through a curve.
- Scripted vehicles are moved by setting their velocity, not by tyre physics. This makes decelerations controllable and is not a vehicle-dynamics simulation. Lane changes show it most: when ScenarioRunner switches to the waypoint in the target lane, `simple_vehicle_control` turns the velocity towards it within one frame, while the heading follows over one to two seconds, so the car slides sideways. Over the seven cut-in scenes the angle between velocity and heading peaked at 7–26° (above 15° in six), and the one-frame jump in sideways velocity implies 25–89 m/s² of lateral acceleration. A real car stays below about 10 m/s² (tyre grip on dry asphalt) and a few degrees of sideslip, and its heading turns before it moves sideways, not after.
- The image-corruption check recognises one failure pattern only.
- Only three generated clips exist so far, all of one scene with one prompt and one seed. Whether the segmentation control should be the semantic or the instance video is not stated in the Cosmos documentation and is open.
- The label-consistency observer is a single detector. A second detector would show which conclusions depend on it.

---

## Repository layout

```
capture/      geometry.py    transforms, projection, boxes (pure NumPy)
              decode.py      depth and instance pixel decoding
              classes.py     categories and semantic tags
              labels.py      ground truth from actor state
              config.py      capture configuration (YAML -> dataclasses)
              weather.py     weather presets and overrides
              recorder.py    the capture loop (random traffic or scenario)
              scenario.py    ScenarioRunner used as a library
              dataset.py     sequence writer and reader
              compare.py     reproducibility metrics
              quality.py     RGB corruption check
              visualize.py   overlays, depth and instance colouring
conditioning/ controls.py    depth, segmentation, instance and edge control images
              video.py       H.264 writer and reader
              export.py      sequence -> control videos, manifest, model input templates
              check.py       compression loss and frame alignment
              jobs.py        Cosmos job packages: window choice, prompts, control combinations
evaluation/   metrics.py     IoU, COCO matching and AP, survival, bootstrap over videos (pure NumPy)
              gt.py          labels of the frames behind a job -> evaluation boxes
              detections.py  detection file format
              inputs.py      which job a detection file belongs to
              evaluate.py    per-video, per-group and paired results, hallucination split
              report.py      tables, survival plot, failure mosaics
cloud/        setup_autodl.sh  install Cosmos Transfer2.5 on a rented GPU (AutoDL or Colab)
              run_jobs.py      run a job package, record time and VRAM
              detect_videos.py COCO detector over generated and CARLA videos (Colab)
notebooks/    06a_diffusion_controlnet.ipynb  diffusion and ControlNet basics on one CARLA frame (Colab)
scenarios/    opendrive.py   OpenDRIVE reader: reference line, lanes, s/t -> world
              logical.py     logical scenarios -> OpenSCENARIO 1.0, kinematic prediction
              sampling.py    grid and Latin hypercube sampling, coverage
              conformance.py specified versus measured
              examples/      one concrete scenario per logical scenario, with a walkthrough
configs/      capture configurations
scripts/      00_hello_carla.py        connection smoke test
              02_gt_demo.py            label statistics on random traffic
              03_capture.py            capture a sequence from a config
              03_compare_runs.py       compare two sequences
              03_inspect_sequence.py   contact sheet of all modalities
              03_check_images.py       scan sequences for corrupted RGB frames
              05_export_controls.py    export control videos and check them
              05_inspect_controls.py   contact sheet decoded from the videos
              04_export_opendrive.py   export the map and validate the reader against CARLA
              04_generate_scenarios.py sample concrete scenarios
              04_run_scenarios.py      capture a directory of scenarios and check conformance
              06_make_cosmos_jobs.py   job packages for Cosmos Transfer2.5
              06a_export_frame.py      one frame and its control maps for the notebook
              07_eval_labels.py        label consistency of generated videos
              07_legacy_crosscheck.py  AP against pycocotools and the original eval_2d.py
tests/        unit tests, no simulator, GPU or torch required
docs/         DATA_FORMAT.md
legacy/       the original real-time pipeline (ROS 2, RTSP, YOLO, OpenPCDet), kept for reference
```

The documents and code comments are in Chinese.

---

## Setup

Tested on Ubuntu 24.04 with an NVIDIA RTX 3090 Ti.

```bash
conda env create -f environment.yml
conda activate carla
pip install -e . --no-deps
```

Run `pip install -e . --no-deps` again after adding a package to `packages` in `pyproject.toml`: the editable install records the package list when it is made, so a new package is not importable until then.

Download [CARLA 0.9.16](https://github.com/carla-simulator/carla/releases/tag/0.9.16) and start the server:

```bash
./CarlaUE4.sh -quality-level=Epic          # add -RenderOffScreen to run without a window
```

The client library version must match the server version exactly.

Scripted scenarios additionally need ScenarioRunner, which is not a pip package:

```bash
git clone --depth 1 --branch v0.9.16 https://github.com/carla-simulator/scenario_runner.git ~/carla/scenario_runner
```

`SCENARIO_RUNNER_ROOT` and `CARLA_ROOT` override the default locations `~/carla/scenario_runner` and `~/carla/CARLA_0.9.16`. Random-traffic capture works without it.

## Usage

```bash
pytest -q                                              # unit tests
python scripts/00_hello_carla.py                       # check the connection

# capture a 10 s sequence, then a second one with the same seed
python scripts/03_capture.py configs/clear_noon.yaml --out data/seq/clear_a
python scripts/03_capture.py configs/clear_noon.yaml --out data/seq/clear_b
python scripts/03_compare_runs.py data/seq/clear_a data/seq/clear_b

# the same traffic in rain, and a side-by-side contact sheet
python scripts/03_capture.py configs/hard_rain_noon.yaml --out data/seq/rain
python scripts/03_inspect_sequence.py data/seq/clear_a data/seq/rain --frames 60
```

```bash
# scripted scenarios: sample, capture each in its own process, check conformance
python scripts/04_export_opendrive.py
python scripts/04_generate_scenarios.py all --method lhs -n 8 --seed 0 --out scenarios/generated/demo
python scripts/04_run_scenarios.py scenarios/generated/demo --out data/scn/demo
```

```bash
# control videos for a captured sequence (no simulator needed)
python scripts/05_export_controls.py data/scn/demo/pedestrian_crossing_0000
python scripts/05_inspect_controls.py data/controls/pedestrian_crossing_0000
```

```bash
# Cosmos job packages; generation and detection run in the cloud (cloud/README.md)
python scripts/06_make_cosmos_jobs.py --name smoke --pack
# label consistency from the detection files that come back
python scripts/07_eval_labels.py --jobs data/cosmos_jobs/smoke --dets data/step7/detections \
    --videos data/step7/videos --out data/step7/eval
python scripts/07_legacy_crosscheck.py
```

Each capture reloads the map and must run as its own process. A 200-frame sequence at 1280×720 takes about 70 s and 480 MB.

---

## Roadmap

- [x] Conda environment, CARLA 0.9.16
- [x] Legacy pipeline running in the new environment
- [x] Exact ground truth with pedestrians, validated against instance segmentation
- [x] Reproducible multi-modal capture: strict sensor synchronisation, depth and segmentation output, poses, calibration, weather, seeds
- [x] Programmatic OpenSCENARIO generation with parameter sweeps, executed in CARLA, with conformance checks
- [x] Control videos (depth, segmentation, edges) for conditional video generation, with compression-loss and alignment checks
- [ ] Zero-shot generation with a world foundation model (pipeline runs; three clips so far)
- [x] Label-consistency evaluation: detection AP against simulator labels, object survival by distance, hallucination rate (first readout on three clips)

---

## Authors

- **Yifan Wang** — maintainer; `capture/`, tests, scripts and the ongoing rework
- **Yue Chen** — original perception pipeline (`legacy/client/`, `legacy/2d/`, `legacy/3d/`)

TU Braunschweig, Institute of Automotive Engineering (IfF).

## License

MIT. The original pipeline is © 2025 Yue Chen; later additions are © 2026 Yifan Wang.
