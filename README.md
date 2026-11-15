# CARLA Synthetic Data Pipeline with Verified Ground Truth

A CARLA-based pipeline for generating labelled driving data, built around one requirement: **every label must be checkable against the rendered image.**

The project started as a real-time 2D/3D perception demo (CARLA + ROS 2 + YOLO + OpenPCDet). It is being reworked into a data pipeline whose output can serve as structured input and reference labels for generative world models, so that the question "do the labels still hold after generation?" can be answered with numbers.

> **Status: work in progress.** Exact ground truth is implemented and validated. Reproducible capture, scenario generation and the generative part are not done yet. See [Roadmap](#roadmap).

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

### Validation

Measured over 400 frames in Town10HD_Opt with 60 vehicles and 60 pedestrians (`scripts/02_gt_demo.py`, seed 0):

| Check | Result |
|---|---|
| Visible pixels of each object that lie inside its projected 3D box | 100% for all six categories |
| Vehicle or pedestrian pixels that belong to no actor | 0 |
| Vehicle or pedestrian pixels without a label | 0.6%, all from actors beyond the 80 m range limit |
| Median pedestrian speed | 1.43 m/s |

### Findings about CARLA 0.9.16

Each of these was established by experiment, and each one affects label quality:

- **Semantic tags.** 18 is motorcycle and 19 is bicycle.
- **Depth encoding.** Planar depth (distance to the image plane, not to the optical centre), with R as the least significant byte.
- **Instance encoding.** The object id is `G + B·256` and equals the actor id (low 16 bits).
- **Static parked vehicles.** The map contains vehicles that are rendered but are not actors, so they have no queryable pose. They are hidden during capture; otherwise they appear in the image without a label.
- **Pedestrian bounding boxes.** CARLA's walker box is a fixed collision capsule about 0.38 m wide. With that box, limbs extended beyond it for 44% of visible pedestrians. Boxes are now computed from the skeleton in every frame.
- **Pedestrian velocity.** AI-controlled walkers report zero velocity while moving.

### Known limitations

- Visibility is a pixel count, not an occlusion ratio. A true ratio needs the unoccluded silhouette of each object.
- The amodal box of thin objects is loose: for pedestrians the visible box is about 62% as wide as the amodal one. Use the visible box as the 2D detection reference.
- Two-wheeler boxes include the rider, whereas COCO labels the rider as a separate person.
- The legacy client in `client/` still writes the old labels. It will be replaced by the new capture loop.

---

## Repository layout

```
capture/      ground truth: geometry, pixel decoding, categories, labels
tests/        29 unit tests, no simulator required
scripts/      00_hello_carla.py      connection smoke test
              01_inspect_frame.py    render one saved frame of the legacy format
              02_gt_demo.py          traffic with exact labels, overlay video, statistics
client/       legacy CARLA client (ROS 2 publishing, RTSP streaming)   -> client/README.md
2d/           legacy YOLO inference and COCO-style evaluation           -> 2d/README.md
3d/           legacy OpenPCDet ROS 2 node and 3D evaluation             -> 3d/README.md
```

The legacy READMEs are in Chinese.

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
python scripts/02_gt_demo.py --frames 300 --out data/gt_demo
```

`02_gt_demo.py` writes `overlay.mp4` (3D wireframes and visible 2D boxes), `labels.jsonl` (one line per frame) and `summary.json` (the statistics above). Pass `--keep-static-vehicles` to see how unlabelled pixels appear when the map's parked vehicles are left in.

---

## Roadmap

- [x] Conda environment, CARLA 0.9.16
- [x] Legacy pipeline running in the new environment
- [x] Exact ground truth with pedestrians, validated against instance segmentation
- [ ] Reproducible multi-modal capture: strict sensor synchronisation, depth and segmentation output, poses, calibration, weather, seeds
- [ ] Programmatic OpenSCENARIO generation with parameter sweeps, executed in CARLA
- [ ] Control videos (depth, segmentation, edges) for conditional video generation
- [ ] Zero-shot generation with a world foundation model
- [ ] Label-consistency evaluation: detection AP against simulator labels, object survival by distance, hallucination rate

---

## Authors

- **Yifan Wang** — maintainer; `capture/`, tests, scripts and the ongoing rework
- **Yue Chen** — original perception pipeline (`client/`, `2d/`, `3d/`)

TU Braunschweig, Institute of Automotive Engineering (IfF).

## License

MIT. The original pipeline is © 2025 Yue Chen; later additions are © 2026 Yifan Wang.
