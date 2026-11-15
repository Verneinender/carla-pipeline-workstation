# CARLA Synthetic Data Pipeline with Verified Ground Truth

A CARLA-based pipeline for generating labelled driving data, built around one requirement: **every label must be checkable against the rendered image.**

The project started as a real-time 2D/3D perception demo (CARLA + ROS 2 + YOLO + OpenPCDet). It is being reworked into a data pipeline whose output can serve as structured input and reference labels for generative world models, so that the question "do the labels still hold after generation?" can be answered with numbers.

> **Status: work in progress.** Exact ground truth and reproducible multi-modal capture are implemented and validated. Scenario generation and the generative part are not done yet. See [Roadmap](#roadmap).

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

### Known limitations

- Visibility is a pixel count, not an occlusion ratio. A true ratio needs the unoccluded silhouette of each object.
- The amodal box of thin objects is loose: for pedestrians the visible box is about 62% as wide as the amodal one. Use the visible box as the 2D detection reference.
- Two-wheeler boxes include the rider, whereas COCO labels the rider as a separate person.
- The semantic LiDAR is an ideal sensor: no intensity, no noise, no dropped points.
- Traffic is random autopilot traffic. Scripted scenarios are the next step.

---

## Repository layout

```
capture/      geometry.py    transforms, projection, boxes (pure NumPy)
              decode.py      depth and instance pixel decoding
              classes.py     categories and semantic tags
              labels.py      ground truth from actor state
              config.py      capture configuration (YAML -> dataclasses)
              weather.py     weather presets and overrides
              recorder.py    the capture loop
              dataset.py     sequence writer and reader
              compare.py     reproducibility metrics
              visualize.py   overlays, depth and instance colouring
configs/      capture configurations: clear noon, hard rain, foggy night
scripts/      00_hello_carla.py        connection smoke test
              02_gt_demo.py            label statistics on random traffic
              03_capture.py            capture a sequence from a config
              03_compare_runs.py       compare two sequences
              03_inspect_sequence.py   contact sheet of all modalities
tests/        44 unit tests, no simulator required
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

Download [CARLA 0.9.16](https://github.com/carla-simulator/carla/releases/tag/0.9.16) and start the server:

```bash
./CarlaUE4.sh -quality-level=Epic          # add -RenderOffScreen to run without a window
```

The client library version must match the server version exactly.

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

Each capture reloads the map and must run as its own process. A 200-frame sequence at 1280×720 takes about 70 s and 480 MB.

---

## Roadmap

- [x] Conda environment, CARLA 0.9.16
- [x] Legacy pipeline running in the new environment
- [x] Exact ground truth with pedestrians, validated against instance segmentation
- [x] Reproducible multi-modal capture: strict sensor synchronisation, depth and segmentation output, poses, calibration, weather, seeds
- [ ] Programmatic OpenSCENARIO generation with parameter sweeps, executed in CARLA
- [ ] Control videos (depth, segmentation, edges) for conditional video generation
- [ ] Zero-shot generation with a world foundation model
- [ ] Label-consistency evaluation: detection AP against simulator labels, object survival by distance, hallucination rate

---

## Authors

- **Yifan Wang** — maintainer; `capture/`, tests, scripts and the ongoing rework
- **Yue Chen** — original perception pipeline (`legacy/client/`, `legacy/2d/`, `legacy/3d/`)

TU Braunschweig, Institute of Automotive Engineering (IfF).

## License

MIT. The original pipeline is © 2025 Yue Chen; later additions are © 2026 Yifan Wang.
