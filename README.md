# Glidance v2.2 — Formally Verified Multi-Model Assistive Obstacle, Stair & Curb Navigator

[![CI Build & Verify](https://img.shields.io/badge/CI-macOS%20arm64%20%7C%20Windows%20x64%20%7C%20Linux%20x64%20%7C%20WASM-2563eb)](#6-ci-cd-automated-testing--reproducible-evaluation)
[![Lean 4 Verification](https://img.shields.io/badge/Lean%204%20Proofs-34%20Theorems%20%7C%200%20sorryAx-059669)](#4-formal-mathematical-verification-lean-4)
[![Rust Dual-Target](https://img.shields.io/badge/Rust%20Core-cdylib%20%2B%20wasm32%20%280.51ms%20P95%29-ea580c)](#3-rust-dual-target-safety-kernel--v-disparity-geometry)
[![ONNX Runtime](https://img.shields.io/badge/Vision%20Stack-Depth--Anything--V2%20%2B%20Dual--Head%20YOLO11%20ONNX-7c3aed)](#2-multi-model-computer-vision-stack--custom-training-pipeline)

**Glidance** is a real-time assistive navigation system that turns a standard smartphone browser into a low-latency obstacle, stair, flat-wall, and curb-drop navigator for blind and low-vision walkers.

Rather than relying on fragile single-model heuristics, Glidance combines **five tightly integrated engineering layers**:
1. **Parallel Multi-Model Vision Inference (`CUDA` / `CoreML` / `CPU SIMD`):** Runs **`Depth-Anything-V2`** monocular depth estimation concurrently with a **Dual-Head ONNX object detector** (`glidance_indoor_v2.onnx` custom-trained on indoor/stair hazards + `yolo11n.onnx` general obstacles, with `YOLOv8s-Worldv2` open-vocabulary fallback).
2. **Custom Dataset Engineering & Fine-Tuning Pipeline:** Programmatically converts `SUNRGBD_seg` pixel-level segmentation masks into tight YOLO bounding boxes via morphological filtering and connected-component extraction, merged with remapped HuggingFace stair/obstacle datasets to close the critical COCO taxonomy gap (COCO lacks `stairs`, `wall`, `door`, `railing`, `pole`, and `manhole`).
3. **Zero-Copy Dual-Target Rust Core (`cdylib` + `wasm32-unknown-unknown`):** Implements a 3-band Theil-Sen V-Disparity ground-plane analyzer, fixed-point EMA smoothing, asymmetric streak hysteresis, and on-device `17.5–21 kHz` ultrasonic sonar DSP (`38 KB` `.wasm`).
4. **Machine-Checked Lean 4 Formal Safety Proofs (`v4.35.0`):** `34` verified theorems (`149` declarations, `0 sorryAx`, `0` custom axioms) proving fail-closed behavior, never-steer-into-danger guarantees, severity dominance, and curb-vs-obstacle mutual exclusion — mirrored 1:1 in `rust_core/src/lib.rs`.
5. **Deterministic CI Replay & 50-Video RTX Stress Benchmarking:** Every PR runs cross-platform Rust/Python/Frontend builds plus GPU-free deterministic replay of real labeled university classroom scenes and a 71.2-second continuous walk, complemented by a 50-video full-pipeline RTX 3050 stress suite (`91.8 / 100` avg health, `0` critical bugs).

> **Safety Disclaimer:** Glidance is a university research & engineering prototype for controlled hallway/classroom evaluation — it is **not** a certified medical device or replacement for a white cane or guide dog.

---

## Executive Benchmark Summary

All numbers below are directly reproducible from scripts and fixtures checked into this repository.

| Evaluation Benchmark | Metric | Naive Baseline | Glidance v2.2 | Evidence / Script |
| :--- | :--- | :---: | :---: | :--- |
| **Real Classroom Photos** (`22` baked scenes from `29` labeled samples) | Overall F1 Score | `10.5%` | **`84.9%`** (`+74.4 pp`) | `scripts/ci_video_replay.py` |
| **Real Classroom Photos** (`22` baked scenes) | Directional Accuracy | `22.7%` | **`72.7%`** (`16/22`) | `backend/tests/fixtures/real_photos_trace.npz` |
| **71.2s Continuous Walk** (`IMG_7723.MOV`, `357` frames) | Golden Timestamp Scenarios | — | **`7 / 7 PASS`** | `backend/tests/fixtures/classroom_walk_trace.npz` |
| **71.2s Continuous Walk** (`357` frames, Rust SIMD replay) | Kernel Replay Latency & Invariants | — | **`0.51 ms` P95 · `0` violations** | `backend/evaluation/trace_replay.py` |
| **50-Video RTX 3050 Stress Test** (`342` sampled frames, 50 scenes) | Self-Diagnostic Health Score | — | **`91.8 / 100`** (`48/50 ≥ 80`) | `scripts/stress_test_50_videos.py` |
| **50-Video RTX 3050 Stress Test** (Parallel Depth + Dual-Head YOLO) | End-to-End GPU Latency | — | **`52.23 ms` median P50** (`~19.1 FPS`) | `P95 = 71.26 ms`, **`0`** critical bugs |
| **Formal Safety Kernel** (`Lean 4 v4.35.0`, `SafeVerify` + `leanchecker`) | Proven Safety Theorems | — | **`34` theorems · `0 sorryAx`** | `formal_verification/Proofs/GlidanceSafety.Solution.lean` |
| **Custom Fine-Tuned `glidance_stairs_v1`** (`11` classes, `416px`) | Validation `mAP@0.5` / `mAP@0.5:0.95` | — | **`0.739` peak (`0.616` final) / `0.453`** | `scripts/train_stairs_detector.py` |
| **Custom Fine-Tuned `glidance_indoor_v2`** (`9` classes, `416px`) | Validation `mAP@0.5` / `mAP@0.5:0.95` | — | **`0.540` / `0.363`** | `scripts/build_indoor_dataset.py` |

![Glidance v2.2 Empirical V-Disparity Point Cloud, RTX 3050 Latency Scatter & 71.2s Walk Telemetry](docs/assets/scientific_telemetry_benchmark.png)

*Figure 1 — Empirical system diagnostics computed directly from real recorded traces (`classroom_walk_trace.npz`, `357` frames) and the 50-video RTX 3050 stress suite (`report_50.json`): **(A)** Dense V-Disparity pixel cloud (`3,580` floor/background points aligned tightly along the Theil-Sen ground-plane prior vs. `2,468` crimson obstacle-excess points exceeding the `+120‰` Lean 4 safety margin); **(B)** 3-band corridor depth field (`LEFT / CENTER / RIGHT`); **(C)** 50-video full-pipeline latency vs. health score (`91.8/100` mean, `52.2 ms` median P50, `0` critical bugs); **(D)** 71.2s continuous walk corridor telemetry with `7/7` passing golden scenarios and `0` Lean 4 invariant violations.*

---

## 1. System Architecture & Real-Time Data Flow

Glidance uses a **Thin-Client Mobile Sensor + Parallel GPU Compute** architecture designed to keep phone battery drain low while delivering sub-60 ms end-to-end obstacle guidance over local Wi-Fi or tethered USB/WebSocket.

```mermaid
flowchart LR
    subgraph Mobile["Smartphone Browser PWA (/?mode=mobile)"]
        CAM["Camera Stream<br/>Aspect-Preserved JPEG"]
        IMU["DeviceOrientation IMU<br/>16-Byte Binary Header<br/>(ts + pitch + roll)"]
        WASM["On-Device Rust WASM<br/>glidance_core.wasm (38 KB)<br/>17.5–21 kHz Ultrasonic Sonar"]
        MEM["360° Spatial Memory<br/>+ Approach-Speed Filter"]
        OUT["3D Binaural HRTF Audio<br/>(iOS/Android Headphones)<br/>+ Priority Haptics + TTS"]
    end

    subgraph Backend["FastAPI GPU Compute Backend (backend/main.py)"]
        WS["wss:///ws/phone<br/>Unpack 16B Header + JPEG"]
        subgraph Parallel["Parallel Inference (ThreadPoolExecutor)"]
            DEPTH["DepthEngine<br/>Depth-Anything-V2<br/>(CUDA / CoreML / ONNX SIMD)<br/>+ Rust CHW Preproc"]
            YOLO["SemanticObjectDetector<br/>Dual-Head ONNX Runtime:<br/>1) glidance_indoor_v2.onnx<br/>2) yolo11n.onnx<br/>(Fallback: YOLOv8s-Worldv2)"]
        end
        RUST["Zero-Copy Rust Safety Kernel<br/>glidance_core (.dll/.dylib/.so)<br/>3-Band Theil-Sen V-Disparity<br/>+ Lean-4 Verified Policy (~0.5ms)"]
        FUSE["Semantic-Metric Fusion<br/>Inner-50% Box Core Median Depth<br/>+ 2-Frame Flat-Wall Debounce<br/>+ Overhead & Narrow-Corridor Guard<br/>+ Steering Hysteresis"]
    end

    subgraph Control["Classroom Projector / Web Dashboards"]
        MC["Mission Control<br/>Live Depth + YOLO Overlay<br/>+ Bird's-Eye Radar"]
        BL["Benchmark Lab<br/>Naive vs Glidance F1<br/>+ Sample Capture"]
    end

    CAM --> WS
    IMU --> WS
    WS --> DEPTH
    WS --> YOLO
    DEPTH --> RUST
    RUST --> FUSE
    YOLO --> FUSE
    DEPTH --> FUSE
    FUSE -->|"Immediate JSON Guidance"| MEM
    WASM --> MEM
    MEM --> OUT
    FUSE -->|"Throttled Overlay (wss:///ws/dashboard)"| MC
    FUSE --> BL
```

### Key Real-Time Systems Design Decisions
- **16-Byte Binary Framing on `/ws/phone`:** Each WebSocket binary frame packs a compact header (`timestamp`, `pitch`, `roll`) directly ahead of the JPEG payload, avoiding JSON base64 bloat and enabling **IMU pitch-aware gating** (suppressing false flat-wall alarms when the walker tilts the phone down toward the floor or up toward the ceiling).
- **Parallel Depth + Dual-Head YOLO Execution:** In `backend/main.py`, `DepthEngine` and `SemanticObjectDetector` execute concurrently inside a `ThreadPoolExecutor` (`0%` accuracy loss, reducing RTX 3050 end-to-end median latency to `52.23 ms`).
- **Guidance-First Reply Priority:** The backend sends the steering JSON back to the walker's smartphone **before** encoding and broadcasting the throttled RGB/Depth overlay to `/ws/dashboard` so projector rendering never blocks walker safety latency.
- **Cross-Platform Hardware Acceleration:** Both `DepthEngine` and `SemanticObjectDetector` auto-select execution providers in priority order: `CUDAExecutionProvider` (with automatic Windows `nvidia/*/bin` cuDNN/CUDA DLL registration) → `CoreMLExecutionProvider` (Apple Silicon M1–M4 Neural Engine + Metal GPU) → `CPUExecutionProvider` (ONNX SIMD).

---

## 2. Multi-Model Computer Vision Stack & Custom Training Pipeline

### 2.1 Why Standard COCO Detectors Are Unsafe for Blind Navigation
Pretrained COCO models (e.g., vanilla `YOLOv8n` / `YOLO11n`) detect `person`, `chair`, `car`, and `bench`, but have **zero classes** for the highest-risk indoor and architectural walking hazards: **`stairs`, `wall`, `door`, `railing`, `pole`, and `manhole`**. Relying on depth alone solves unknown geometry (walls, drops, pillars), while relying on COCO alone misses stairs and doors entirely.

Glidance resolves this with a **5-model modular vision stack** bundled under `backend/data/models/` and `backend/.cache/`:

| Model Artifact | Role in Pipeline | Classes / Output | Input Size | Size | Runtime / Provider |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **`Depth-Anything-V2`** (`Metric-Indoor-Small`, `Small-FP16`, `Small-Q8`, `Base-FP16`, `Large-FP16`) | Dense monocular metric/relative depth map for 3-band V-Disparity ground plane & object distance | Dense `H×W` depth field (ViT-14 patch-aligned) | `280–336px` | `27–668 MB` | ONNX Runtime (`CUDA` / `CoreML` / `CPU`) or PyTorch FP16 |
| **`glidance_indoor_v2.onnx`** *(Custom Fine-Tuned)* | **Primary ONNX Head:** Indoor architecture + stairs (`conf ≥ 0.50`) | **9 classes:** `stairs, wall, chair, table, door, couch, person, box, bed` | `416×416` | `10.5 MB` | ONNX Runtime (`CUDA` / `CoreML` / `CPU`) |
| **`glidance_stairs_v1.onnx`** *(Custom Fine-Tuned)* | **Specialized Outdoor/Stairs Head:** Stairs & street walking obstacles | **11 classes:** `stairs, person, chair, bench, railing, pole, trash can, manhole, car, bicycle, dog` | `416×416` | `10.5 MB` | ONNX Runtime (`CUDA` / `CoreML` / `CPU`) |
| **`yolo11n.onnx`** *(Companion Head)* | **Secondary General-Obstacle Head:** Runs alongside custom head at identical `416×416` tensor layout (`conf ≥ 0.38`) | 80 COCO classes filtered to `WALKING_OBSTACLE_CLASSES` | `416×416` | `10.6 MB` | ONNX Runtime (`CUDA` / `CoreML` / `CPU`) |
| **`yolov8s-worldv2.pt`** *(Open-Vocabulary Fallback)* | Zero-shot promptable fallback when ONNX is unavailable (`conf ≥ 0.28`) | **22 prompted walking classes** (`WALKING_WORLD_CLASSES`, incl. `glass door`, `curb`, `pillar`, `step`) | `320px` | `25.9 MB` | Ultralytics PyTorch (`CUDA` / `MPS` / `CPU`) |

### 2.2 Dataset Engineering: How Both Custom Datasets Were Constructed

#### Dataset A — Stairs & Outdoor Walking Obstacles (`scripts/download_stairs_dataset.py`)
- **Source:** HuggingFace [`Abtinzandi/Obstacle-Detection-Dataset-YOLO`](https://huggingface.co/datasets/Abtinzandi/Obstacle-Detection-Dataset-YOLO) (sharded train/valid/test splits).
- **Taxonomy Remapping (`SRC_TO_DST`):** Filtered and remapped the raw multi-purpose obstacle ontology into a compact **11-class blind-navigation taxonomy** (`0: stairs`, `1: person`, `2: chair`, `3: bench`, `4: railing`, `5: pole`, `6: trash can`, `7: manhole`, `8: car`, `9: bicycle`, `10: dog`), discarding images with zero navigation-relevant annotations.
- **Class-Balanced Stratified Sampling:** Explicitly oversampled high-severity `stairs` scenes (`260` stairs + `60` non-stair obstacle negatives in train) to eliminate class collapse on staircases.
- **Final Split Size:** **`425` curated images** (`320` train / `70` val / `35` test).

#### Dataset B — Unified Indoor Architecture + Stairs (`scripts/build_indoor_dataset.py`)
- **Sources:** Combined real indoor RGB-D segmentation frames from HuggingFace [`wyrx/SUNRGBD_seg`](https://huggingface.co/datasets/wyrx/SUNRGBD_seg) (Parquet shard) with remapped stair/person/chair scenes from Dataset A.
- **Mask-to-YOLO Bounding-Box Conversion Algorithm (`_mask_to_yolo_lines`):**
  1. Grouped semantically equivalent SUNRGBD pixel classes into unified navigation targets (e.g., `table` + `desk` + `counter` → `table`; `sofa` → `couch`; `wall`, `door`, `chair`, `person`, `box`, `bed`).
  2. Applied a **`5×5` morphological opening** (`cv2.morphologyEx(..., cv2.MORPH_OPEN)`) to eliminate thin 1–3 px segmentation slivers and edge noise.
  3. Extracted individual object instances via **8-connected component analysis** (`cv2.connectedComponentsWithStats`).
  4. Enforced **per-class minimum area thresholds** (`MIN_AREA_BY_CLS`: `wall ≥ 6.0%`, `bed ≥ 3.0%`, `couch ≥ 2.5%`, `door ≥ 2.0%`, `table ≥ 1.8%`, `chair ≥ 1.2%`, `person ≥ 1.2%`, `box ≥ 1.0%`) so distant background fragments never pollute training gradients.
- **Final Split Size:** **`760` curated images** (`580` train / `115` val / `65` test) across **9 unified indoor+stair classes**.

#### Dataset C — Real University Classroom & Hallway Evaluation Suite (`backend/data/samples/`)
- Captured **29 real-world smartphone scenes** (`metadata.json`) in university classrooms, corridors, and stairwells: `6 clear` (including **2 narrow passable gap tests** where obstacles flank left and right while the center aisle remains walkable), `5 obstacle_left`, `8 obstacle_center`, `5 obstacle_right`, and `5 curb_drop`.
- Recorded a **71.2-second continuous classroom walk (`IMG_7723.MOV`, `357` frames)** and pre-baked both depth + YOLO tensors into deterministic `.npz` fixtures (`scripts/bake_video_trace.py`) for sub-second GPU-free CI regression testing.

### 2.3 Training Configuration & Hyperparameters

Both custom models were fine-tuned from pretrained **`yolo11n.pt`** weights (`scripts/train_stairs_detector.py`) on an **NVIDIA RTX 3050 Laptop GPU** using mixed precision (`AMP = true`), deterministic seeding (`seed = 0`, `deterministic = true`), and domain-calibrated augmentations:

| Hyperparameter | `glidance_stairs_v1` | `glidance_indoor_v2` | Engineering Rationale |
| :--- | :---: | :---: | :--- |
| **Base Architecture** | `YOLO11n` (`yolo11n.pt`) | `YOLO11n` (`yolo11n.pt`) | Ultra-fast ONNX CUDA latency (~10–20 ms/head) for real-time walking |
| **Input Resolution (`imgsz`)** | `416 × 416` | `416 × 416` | Matches companion `yolo11n.onnx` head so both heads share one letterbox preprocessing pass |
| **Epochs / Patience** | `15` / `8` | `12` / `8` | Prevents overfitting on compact curated datasets |
| **Batch Size / Precision** | `16` / `AMP (FP16)` | `16` / `AMP (FP16)` | Maximizes RTX 3050 4 GB VRAM utilization |
| **Optimizer & LR Schedule** | `auto`, `lr0=0.01`, `lrf=0.01`, `warmup=3.0` | `auto`, `lr0=0.01`, `lrf=0.01`, `warmup=3.0` | Smooth warmup stabilizes custom class head convergence |
| **Loss Weights (`box / cls / dfl`)** | `7.5 / 0.5 / 1.5` | `7.5 / 0.5 / 1.5` | High box-localization weight ensures tight bounding boxes for core-depth sampling |
| **Geometric Augmentations** | `fliplr=0.5`, **`flipud=0.0`**, `scale=0.5`, `translate=0.1` | `fliplr=0.5`, **`flipud=0.0`**, `scale=0.5`, `translate=0.1` | **`flipud=0.0` is mandatory:** upside-down stairs/floors violate camera gravity priors |
| **Color & Regularization** | `mosaic=1.0` (`close_mosaic=10`), `randaugment`, `erasing=0.4`, HSV jitter | `mosaic=1.0` (`close_mosaic=10`), `randaugment`, `erasing=0.4`, HSV jitter | Robustness to hallway lighting shifts, glare, and partial occlusion |
| **Export Format** | ONNX (`opset` static `416×416`) | ONNX (`opset` static `416×416`) | Zero-PyTorch plug-and-play deployment via `onnxruntime-gpu` / CoreML |

### 2.4 Quantitative Training Results & Validation Plots

Exact validation metrics extracted verbatim from Ultralytics `results.csv` logs:

| Model | Dataset Size | Training Time (RTX 3050) | Val Box Loss (`Ep 1 → Final`) | Val Cls Loss (`Ep 1 → Final`) | Peak `mAP@0.5` | Final `mAP@0.5` | Best `mAP@0.5:0.95` | Peak Precision / Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`glidance_stairs_v1`** | `425` imgs (`11` cls) | `928s` (`15.5 min`, 15 ep) | `1.214 → 0.889` | `10.049 → 0.706` | **`0.739`** *(ep 6)* | **`0.616`** *(ep 15)* | **`0.453`** *(ep 15)* | **`0.904` / `0.567`** |
| **`glidance_indoor_v2`** | `760` imgs (`9` cls) | `1,436s` (`23.9 min`, 12 ep) | `1.290 → 1.099` | `4.606 → 1.193` | **`0.540`** *(ep 11)* | **`0.539`** *(ep 12)* | **`0.363`** *(ep 12)* | **`0.630` / `0.553`** |

> **Engineering Note on Loss Convergence:** Both runs exhibit clean, monotonic validation box-loss and classification-loss decay without late-epoch divergence (`val/cls_loss` dropped `14.2×` on `stairs_v1` and `3.9×` on `indoor_v2`), while `mAP@0.5:0.95` improved steadily through the final epoch (`+85%` on `stairs_v1`, `+179%` on `indoor_v2`).

#### Training Curves & Normalized Confusion Matrices

| `glidance_stairs_v1` Training Curves (`11` classes) | `glidance_stairs_v1` Normalized Confusion Matrix |
| :---: | :---: |
| ![glidance_stairs_v1 results](docs/assets/stairs_v1_results.png) | ![glidance_stairs_v1 confusion matrix](docs/assets/stairs_v1_confusion_matrix.png) |

| `glidance_indoor_v2` Training Curves (`9` classes) | `glidance_indoor_v2` Normalized Confusion Matrix |
| :---: | :---: |
| ![glidance_indoor_v2 results](docs/assets/indoor_v2_results.png) | ![glidance_indoor_v2 confusion matrix](docs/assets/indoor_v2_confusion_matrix.png) |

#### Dataset Bounding-Box Spatial Distributions, Precision-Recall / F1 Curves & Validation Predictions

| `glidance_indoor_v2` Label & Anchor Density Scatter (`760` imgs) | `glidance_stairs_v1` Label & Anchor Density Scatter (`425` imgs) |
| :---: | :---: |
| ![indoor_v2 labels scatter](docs/assets/indoor_v2_labels_scatter.jpg) | ![stairs_v1 labels scatter](docs/assets/stairs_v1_labels_scatter.jpg) |

| `glidance_indoor_v2` Precision-Recall Curve | `glidance_indoor_v2` F1-Confidence Curve |
| :---: | :---: |
| ![indoor_v2 PR curve](docs/assets/indoor_v2_pr_curve.png) | ![indoor_v2 F1 curve](docs/assets/indoor_v2_f1_curve.png) |

| `glidance_indoor_v2` Held-Out Validation Detections | `glidance_stairs_v1` Held-Out Validation Detections |
| :---: | :---: |
| ![indoor_v2 validation predictions](docs/assets/indoor_v2_val_preds.jpg) | ![stairs_v1 validation predictions](docs/assets/stairs_v1_val_preds.jpg) |

### 2.5 Dual-Head ONNX Inference & Semantic-Metric Fusion (`object_detector.py` + `hazard_detector.py`)
1. **Shared-Tensor Dual-Head Execution:** `SemanticObjectDetector._try_load_onnx` loads `glidance_indoor_v2.onnx` as the primary head (`conf ≥ 0.50`) and attaches `yolo11n.onnx` as a companion general-obstacle head (`conf ≥ 0.38`) whenever input shapes match (`416×416`). Both heads share a single letterbox resize, decode raw detections via `cv2.dnn.NMSBoxes(..., iou=0.45)`, and discard spurious micro-boxes (`area < 1.5%` of frame).
2. **Inner-50% Core Median Depth (`estimate_box_distance_m`):** Instead of averaging depth over the entire bounding box (which includes far background walls/floors at box corners), Glidance crops the inner `50%` core (`[x1 + 0.25·w, x2 - 0.25·w] × [y1 + 0.25·h, y2 - 0.25·h]`) and takes the median metric depth clipped to `[0.25 m, 15.0 m]`, classifying `≤ 1.25 m` as `danger` and `≤ 2.25 m` as `caution`.
3. **Multi-Stage Safety Fusion (`hazard_detector.py`):**
   - `fuse_yolo_with_verified_hazard`: Merges semantic labels (`stairs`, `person`, `chair`, `door`, `wall`) with the verified Rust geometric hazard map while preserving overhead-hazard `STOP` priority.
   - `detect_close_flat_wall_or_door` & `fuse_relative_planar_wall`: Detects textureless close walls/doors where relative depth contrast collapses, protected by **IMU pitch gating**, **metric sanity bounds**, and a **2-frame debounce** to prevent transient false stops.
   - **Narrow-Corridor Handling & Steering Hysteresis:** Distinguishes physically passable narrow aisles from blocked corridors and stabilizes left/right veer transitions to prevent rapid oscillation.

---

## 3. Rust Dual-Target Safety Kernel & V-Disparity Geometry

The entire performance-critical geometry and decision kernel lives in [`rust_core/src/lib.rs`](rust_core/src/lib.rs) (`74 KB`, zero external runtime bloat) and compiles to **two targets**:
- **Native Shared Library (`cdylib`):** `glidance_core.dll` (Windows x64) / `libglidance_core.dylib` (macOS Apple Silicon) / `libglidance_core.so` (Linux x64) — called zero-copy from Python via `ctypes` (`glidance_rgb_to_chw_norm`, `glidance_normalize_depth_inplace`, `analyze_frame_slice`). Executes in **`~0.04–0.51 ms/frame`**.
- **WebAssembly (`wasm32-unknown-unknown`):** [`frontend/public/glidance_core.wasm`](frontend/public/glidance_core.wasm) (`38 KB`) — runs on-device in the smartphone browser for real-time **17.5–21 kHz Ultrasonic Bat-Sonar** matched-filter DSP.

### Core Algorithmic Components in `rust_core/src/lib.rs`
- **3-Band Theil-Sen V-Disparity Ground Plane:** Fits a robust median-slope floor prior across three horizontal corridors (`left`, `center`, `right`), isolating vertical obstacles protruding above the floor plane (`compute_excess`) even on sloped hallways or tilted phone angles.
- **Fixed-Point Integer EMA (`ema_step`):** Deterministic `[0..1000]` permille exponential moving average guaranteeing zero floating-point drift across CPU architectures and exact correspondence with the Lean 4 proofs.
- **Asymmetric Streak Hysteresis (`classify_zone`):** Transient single-frame spikes warn as `caution` without false `danger`, whereas `confirm_frames` consecutive hazard frames deterministically escalate to `danger`.
- **Wall-Collapse Override (`wall_override`) & Curb-vs-Obstacle Mutual Exclusion (`is_true_curb_drop`):** Prevents flat close walls from disappearing under min-max normalization and prevents upright floor obstacles (boxes, chair legs, reflections) from masquerading as downward stair/curb drops.

---

## 4. Formal Mathematical Verification (Lean 4)

Unlike empirical tests that only check finite inputs, Glidance's core decision and geometry logic is **mathematically proven over all possible states** in **Lean 4 (`v4.35.0`)** under [`formal_verification/`](formal_verification/README.md):

- **Specification:** [`formal_verification/Specs/GlidanceSafety.Target.lean`](formal_verification/Specs/GlidanceSafety.Target.lean)
- **Complete Proofs:** [`formal_verification/Proofs/GlidanceSafety.Solution.lean`](formal_verification/Proofs/GlidanceSafety.Solution.lean)
- **Verification Audit:** **`149`** declarations, **`34`** theorems (`6` non-vacuous satisfiability witnesses + `28` safety, projective-geometry, and hysteresis invariants), **`0 sorryAx`**, **`0`** custom axioms, **`0`** `unsafe`/`partial` declarations — checked by `SafeVerify` + `leanchecker` (`EXIT 0`).

| Theorem Group | Key Lean 4 Theorems | Proven Guarantee |
| :--- | :--- | :--- |
| **Fail-Closed Telemetry** | `decideGuidance_failClosed` | Stale/dropped frames (`frameFresh = false`) deterministically force `STOP` (`danger`) — never `PATH CLEAR`. |
| **Strict Severity Dominance** | `decideGuidance_severity_dominance`, `decideGuidance_severity_exact` | `overallSeverity == max(L, C, R, curb)` on every fresh frame — eliminates severity-downgrade bugs. |
| **Never Steer Into Danger** | `decideGuidance_never_veer_left_danger`, `_right_danger`, `_all_danger_stop` | `VEER_LEFT` mathematically implies `left ≠ danger`; `VEER_RIGHT` implies `right ≠ danger`; full blockage forces `STOP`. |
| **Optimal Safe Escape** | `decideGuidance_escape_exists`, `_escape_prefers_lower_severity`, `_symmetric_caution_centered` | Never freezes when a safe lateral corridor exists, prefers `clear` over `caution`, and removes directional bias. |
| **Floor & Wall Geometry** | `flatFloor_profile_zero_excess`, `wallOverride_uniform_close_wall` | Bounded tilted floors produce identically `0` excess; uniform close walls (`spread ≤ 80‰`, `upperMedian ≥ 700‰`) force `1000‰` danger. |
| **Curb Mutual Exclusion** | `curb_obstacle_mutual_exclusion`, `isTrueCurbDrop_sound` | Upright floor obstacles (`fgExcess > 120‰`) can never falsely trigger `CURB_DROP`. |
| **EMA & Hysteresis Soundness** | `emaStep_convex`, `shortBurst_not_confirmed`, `consecutiveHazard_confirms` | EMA stays strictly inside `[min, max] ⊆ [0..1000]`; short spikes cannot trigger `danger`; `confirmFrames` consecutive hits deterministically confirm. |

---

## 5. Multimodal Mobile Interface & Audio/Haptic UX (`frontend/`)

Built as a responsive TypeScript + React + Vite HTTPS PWA with three dedicated modes:
- **Mobile Walker HUD (`/?mode=mobile`, `MobileWalker.tsx`):** Fullscreen camera view with Torch Flashlight toggle, English *"Describe Scene"* narration, approach-speed detector (with `> 6.5 m/s` cross-object ID-swap spike rejection), 360° **Spatial Memory** (`spatialMemory.ts`), and on-device WASM **Ultrasonic Bat-Sonar** (`ultrasonicSonar.ts`).
- **Cross-Platform 3D Binaural HRTF Audio (`spatialAudio.ts`):** Verified by `10` automated tests (`spatialAudio.test.ts`), supporting both **iOS & Android Headphones 3D Stereo mode** (directional panning + distance attenuation) and priority-preempting vibration patterns (`haptics.ts`).
- **Mission Control & Benchmark Lab (`MissionControl.tsx`, `BenchmarkLab.tsx`):** Real-time projector dashboards featuring live Depth + YOLO overlays (`RgbBoxOverlay.tsx`), a **Bird's-Eye Corridor Radar** (`BirdEyeRadar.tsx`), P50/P95 **Latency Sparkline** (`LatencySparkline.tsx`), and interactive Naive-vs-Glidance dataset benchmarking.

---

## 6. CI/CD, Automated Testing & Reproducible Evaluation

### 6.1 Cross-Platform GitHub Actions Pipeline (`.github/workflows/ci-build.yml`)
Every push and pull request to `main` executes a **3-OS native matrix + frontend build**:
1. **Rust Kernel (`macos-15` arm64, `windows-latest` x64, `ubuntu-latest` x64):** Runs `cargo test --release` (`6` unit/counterexample tests), builds native `cdylib` + `wasm32-unknown-unknown`, and installs the freshly compiled binary into `backend/vision/`.
2. **Backend Verification (`Python 3.11`):** Runs `pytest -v backend/tests/test_hazard_and_api.py` (`17` tests verifying **Rust-vs-NumPy bit-level parity**, adversarial edge cases, calibration API, and WebSocket binary protocol).
3. **Deterministic CI Video & Photo Replay (`scripts/ci_video_replay.py --github-summary`):** Replays `22` baked real classroom photos + `357` frames of `IMG_7723.MOV` in `< 0.3s` without a GPU, checks Lean 4 runtime invariants on every frame, enforces `min-score` & `min-photo-f1` gates, and publishes a Markdown scorecard to `$GITHUB_STEP_SUMMARY`.
4. **Frontend PWA (`Node 22`):** Runs `npm ci && npm run build` (strict TypeScript compilation + Vite production bundle).

### 6.2 50-Video Full-Pipeline RTX Stress Benchmark (`scripts/stress_test_50_videos.py`)
To evaluate generalization outside university hallways, we tested the full production stack (**Depth-Anything-V2 Small-FP16 + Dual-Head ONNX CUDA + Rust SIMD + 2-frame Flat-Wall Debounce**) across **50 diverse Wikimedia Commons walking videos** (underpasses, subways, malls, sidewalks, stairs, parks, corridors, markets, crowds — `342` analyzed frames):
- **Average Health Score:** **`91.8 / 100`** (`min = 76`, `max = 100`, **`48 / 50`** videos scoring `≥ 80`)
- **Critical Safety Bugs:** **`0`** | **Directional Contradictions:** **`0`**
- **End-to-End GPU Latency:** **Median P50 = `52.23 ms`** (`~19.1 FPS`), Avg P50 = `55.95 ms`, Avg P95 = `71.26 ms`
- **Top Semantic Detections:** `person` (`348`), `chair` (`64`), `car` (`63`), `table` (`50`), `stairs` (`50`), `bed` (`44`), `wall` (`41`), `couch` (`19`), `potted plant` (`11`), `truck` (`8`), `door` (`6`).

---

## 7. Backend API Surface (`backend/main.py`)

| Protocol & Endpoint | Purpose |
| :--- | :--- |
| `GET /api/health` | Engine runtime, active device (`cuda-onnx`/`coreml-onnx`/`cpu`), Rust kernel status, YOLO status, P50/P95 server latency |
| `GET /api/network-info` | Auto-detects active LAN IPv4 for instant smartphone QR-code pairing (`https://<LAN_IP>:5173/?mode=mobile`) |
| `GET / PUT /api/calibration` | Reads or hot-updates live `CalibrationConfig` thresholds across active sessions |
| `GET / POST / DELETE /api/samples` | Manages the real labeled evaluation dataset (`backend/data/samples/`) |
| `POST /api/benchmark/run` | Runs live Naive vs. Glidance evaluation across labeled samples and returns `BenchmarkReport` |
| `GET /api/demo-scenes` & `POST /api/demo-scenes/simulate` | Replays synthetic & real verification scenarios without a live phone |
| `WS /ws/phone` | Full-duplex binary stream: receives `16B IMU + JPEG`, returns immediate `GuidancePayload` JSON |
| `WS /ws/dashboard` | Broadcasts throttled Depth + YOLO overlays and telemetry to Mission Control / Benchmark Lab |

---

## 8. Repository Structure

```text
Glidance-walk/
├── .github/workflows/ci-build.yml        # 3-OS Rust + WASM + Pytest + CI Replay + Vite PWA workflow
├── backend/
│   ├── main.py                           # FastAPI server, parallel Depth+YOLO ThreadPoolExecutor, WS endpoints
│   ├── schemas.py                        # Pydantic telemetry, guidance & benchmark contracts
│   ├── vision/
│   │   ├── depth_engine.py               # Depth-Anything-V2 (CUDA/CoreML/ONNX SIMD) + Rust CHW preproc
│   │   ├── object_detector.py            # Dual-Head ONNX (glidance_indoor_v2 + yolo11n) & YOLOv8s-Worldv2
│   │   ├── hazard_detector.py            # Rust FFI bridge, semantic-metric fusion, flat-wall debounce, hysteresis
│   │   └── baseline_naive.py             # Naive depth-threshold baseline for benchmark comparison
│   ├── evaluation/                       # benchmark_runner, dataset_store, trace_replay, video_diagnostics
│   ├── data/
│   │   ├── models/                       # Bundled ONNX & PT weights (indoor_v2, stairs_v1, yolo11n, worldv2)
│   │   └── samples/                      # 29 real labeled university hallway, wall & stair scenes
│   └── tests/                            # 17 Pytest tests + deterministic .npz replay fixtures
├── rust_core/
│   ├── Cargo.toml                        # Dual cdylib + wasm32-unknown-unknown crate
│   └── src/lib.rs                        # 74 KB SIMD V-Disparity, EMA, hysteresis, ultrasonic DSP & 6 Rust tests
├── formal_verification/
│   ├── Specs/GlidanceSafety.Target.lean  # Formal safety specification
│   └── Proofs/GlidanceSafety.Solution.lean # 34 machine-checked Lean 4 theorems (0 sorryAx)
├── frontend/
│   ├── public/glidance_core.wasm         # Prebuilt 38 KB WebAssembly ultrasonic DSP module
│   └── src/
│       ├── pages/                        # MobileWalker, MissionControl, BenchmarkLab
│       ├── components/                   # BirdEyeRadar, RgbBoxOverlay, SteeringBanner, LatencySparkline
│       └── services/                     # spatialAudio (+10 tests), haptics, spatialMemory, ultrasonicSonar, camera
├── scripts/
│   ├── download_stairs_dataset.py        # HuggingFace 11-class stairs/obstacles downloader & remapper
│   ├── build_indoor_dataset.py           # SUNRGBD_seg mask -> morphological connected-component YOLO builder
│   ├── train_stairs_detector.py          # YOLO11 fine-tuning & static ONNX exporter
│   ├── ci_video_replay.py                # Deterministic <0.3s CI photo + 71s walk evaluator
│   └── stress_test_50_videos.py          # 50-video full-pipeline RTX stress benchmark
└── docs/assets/                          # Training curves & normalized confusion matrices
```

---

## 9. Quick Start & Reproduction Commands

### 9.1 Run the Full Application (Backend + HTTPS Mobile Frontend)
```powershell
# 1. Install Python dependencies (ONNX Runtime runs plug-and-play without requiring PyTorch)
pip install -r backend/requirements.txt

# 2. Install Frontend dependencies
cd frontend && npm install && cd ..

# 3. Terminal 1 — Start FastAPI GPU/ONNX backend
uvicorn backend.main:app --host 127.0.0.1 --port 8000

# 4. Terminal 2 — Start HTTPS Vite frontend & WebSocket proxy
cd frontend && npm run dev
```

### 9.2 Build the Dual-Target Rust Core (Optional — Prebuilt Binaries Included)
```bash
cd rust_core
cargo test --release
cargo build --release
cargo build --target wasm32-unknown-unknown --release
```

### 9.3 Run the Complete Verification Suite
```powershell
# Rust safety kernel unit & counterexample tests (6 tests)
cd rust_core && cargo test --release && cd ..

# Python parity (Rust vs NumPy), fusion & API/WS tests (17 tests)
python -m pytest -v backend/tests/test_hazard_and_api.py

# Deterministic CI evaluation (22 real photos + 71.2s classroom walk, < 0.3s)
python scripts/ci_video_replay.py

# Frontend strict TypeScript check & production PWA build
cd frontend && npm run build
```

### 9.4 Reproduce Custom Model Dataset Creation & Training
```powershell
# 1. Build 11-class stairs & walking obstacles dataset (425 images)
python scripts/download_stairs_dataset.py --out D:\glidance_datasets\stairs_obstacles

# 2. Build 9-class SUNRGBD_seg + stairs unified indoor dataset (760 images)
python scripts/build_indoor_dataset.py --out D:\glidance_datasets\glidance_indoor_v2

# 3. Fine-tune YOLO11n and export static 416x416 ONNX
python scripts/train_stairs_detector.py --model yolo11n.pt --data D:\glidance_datasets\glidance_indoor_v2\data.yaml --epochs 12 --batch 16 --imgsz 416 --name glidance_indoor_v2
```

---

## 10. Known Engineering Limitations & Roadmap

In the spirit of transparent engineering, we actively track remaining edge cases flagged by our automated diagnostics:
- **Compact Custom Training Sets (`425` & `760` images):** While `glidance_stairs_v1` (`0.739` peak `mAP@0.5`) and `glidance_indoor_v2` (`0.540` `mAP@0.5`) dramatically close the COCO taxonomy gap, scaling to `5,000+` real egocentric smartphone frames (including low-light & wet-floor reflections) will further improve recall on low-contrast stairs and doors.
- **Monocular Depth on Clear Glass & Mirrors:** Single-camera depth models (`Depth-Anything-V2`) can see through transparent glass partitions; our on-device `17.5–21 kHz` WASM ultrasonic sonar (`ultrasonicSonar.ts`) provides acoustic redundancy at close range, and future versions will fuse acoustic reflection confidence directly into the Rust safety kernel.
- **Single-Frame Flicker vs. Reaction Speed Trade-off:** As reported by `scripts/ci_video_replay.py`, tight `confirm_frames` maximizes reaction speed on fast obstacles at the cost of occasional 1-frame alert bursts; ongoing tuning balances `confirm_frames` and steering hysteresis for smoother audio narration.

---

## 11. Hackathon Presentation & Live Demo

- **Presentation Deck:** [HACKATON.pdf](https://github.com/Dumabv/Glidance-walk/blob/main/HACKATON.pdf)

During the hackathon pitch, we presented the project with memes to engage the audience and followed up with a **live blindfolded demonstration** — navigating a custom-built obstacle maze using Glidance and successfully completing the course.

---

## 12. Project Team

This project was developed by:
- **Coltuc Veaceslav**
- **Rosca Gabriel**
- **Bejan Dmitrii**
