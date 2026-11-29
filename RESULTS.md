# Optimization Benchmark Results & Verification Scorecard

## 1. System & Test Environment
- **Platform:** Windows 11
- **CPU:** Intel/AMD 4 Physical Cores, 8 Logical Threads (SMT/Hyperthreading enabled)
- **Runtime:** Python 3.12, ONNX Runtime (`CPUExecutionProvider`), OpenCV (`opencv-python-headless`)
- **Models:** YOLOv8n-face (`models/yolov8n-face.onnx`, SHA-256: `8978e3c...`) and InsightFace ArcFace `w600k_mbf` (`models/w600k_mbf.onnx`, SHA-256: `9cc6e4a...`) — weights unmodified.
- **Evaluation Suite:** `eval.py` external process instrumentation and scorecard generator.

---

## 2. Benchmark Scorecard Comparison (`record_20250620_184302.mp4`)

Tested on primary benchmark video (1502 frames, 60.0 s of 1080p video at 25.03 fps):

| Metric | Original Baseline | Phase 1 (YOLO Engine) | Phase 2 (Prefetch Queue) | Final (Phases 1–4 Optimized) | Net Change |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Throughput (FPS)** | **3.47 fps** | 5.37 fps | 8.86 fps | **8.61 – 8.88 fps** | **+148% to +156% (2.48× – 2.56× speedup)** |
| **Real-time Ratio** | 0.14× | 0.21× | 0.35× | **0.34× – 0.35×** | **+150% throughput gain** |
| **P50 Latency** | 15,060.7 ms | 12,040.1 ms | 1,150.8 ms | **1,151.0 – 1,200.6 ms** | **-92.0% to -92.4% latency drop** |
| **P95 Latency** | 16,163.7 ms | 12,850.5 ms | 1,353.9 ms | **1,339.2 – 1,378.3 ms** | **-91.5% to -91.7% latency drop** |
| **Worst-case Latency**| 19,462.0 ms | 13,990.2 ms | 1,643.0 ms | **1,683.9 – 1,780.6 ms** | **-90.8% to -91.3%** |
| **Peak RAM (RSS)** | 787 MB | 798 MB | 380 MB | **376 – 380 MB** | **-52% memory reduction (-411 MB)** |
| **CPU Time** | 513.2 CPU-s | 368.5 CPU-s | 333.1 CPU-s | **333.2 – 340.2 CPU-s** | **-34% to -35% total CPU energy savings** |
| **Active CPU Cores** | 1.18 cores | 1.95 cores | 1.95 cores | **1.90 – 1.99 cores** | SMT thrashing eliminated |
| **Baseline Match** | 2 / 2 events | 2 / 2 events | 2 / 2 events | **2 / 2 events (100%)** | **Exact match across all fields** |
| **Output Integrity** | PASS | PASS | PASS | **PASS** | **Zero broken rows, logs, crops** |

---

## 3. Multi-Video Generalization Scorecards

To ensure no overfitting or dataset-specific behavior, the optimized pipeline was evaluated across diverse video sources:

| Video Source | Resolution / FPS | Video Duration | Total Frames | Throughput (FPS) | P50 Latency | Peak RAM | Unique Visitors | Total Events | Verification Check |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `record_20250620_184302.mp4` | 1920×1080 @ 25.03 | 60.0 s | 1502 | **8.61 fps** | 1,200.6 ms | 380 MB | 1 visitor | 2 events | **PASS (100% baseline match)** |
| `record_20250620_183903.mp4` | 1920×1080 @ 25.03 | 60.0 s | 1502 | **6.40 fps** | 1,591.2 ms | 376 MB | 6 visitors | 12 events | **PASS (12 events, 6 visitors)** |
| `video_sample1.mp4` | 3840×2160 @ 29.97 | 8.0 s | 240 | **7.11 fps** | 994.5 ms | 564 MB | 6 visitors | 12 events | **PASS (12 events, 6 visitors)** |

---

## 4. Crash Recovery & Durability Test (`--kill-after 4.0`)

The pipeline was subjected to hard termination (`proc.kill()`, `TerminateProcess`) immediately following a database transaction write:

- **Kill Mechanism:** Monitored file size/mtime change of `visitors.db` and immediately issued uncatchable `TerminateProcess`.
- **Pre-Recovery Audit (`check_after_kill`):**
  - Database readability: PASS (WAL journal readable and uncorrupted).
  - Face crops on disk: PASS (every database row and complete `events.jsonl` entry pointed to an intact JPEG crop).
  - Record consistency: PASS (zero unlinked JSONL lines).
- **Restart & Reconciliation Audit:**
  - `_reconcile_jsonl()` cleaned up torn state and uncommitted temp files.
  - Re-run completed the remaining video seamlessly.
  - Final output check: **PASS: 2 events, 1 visitors — every entry has an exit; every event has its crop, database row, and log line.**

---

## 5. Summary of Implemented Optimizations

1. **Phase 1: YOLO Detection Engine & Thread Topology**
   - Eliminated per-detection ONNX session recreation by caching `self.session` in `Detector.__init__`.
   - Set `intra_op_num_threads` to physical core count (`psutil.cpu_count(logical=False)`) and `inter_op_num_threads = 1`, avoiding hyperthreading/SMT core thrashing.
   - Configured `ExecutionMode.ORT_SEQUENTIAL` and `GraphOptimizationLevel.ORT_ENABLE_ALL`.
   - Implemented mathematically equivalent logit pre-filtering (`self.conf_logit = float(-np.log(1.0 / self.conf - 1.0))`) before Sigmoid activation.

2. **Phase 2: Memory & Prefetch Queue Tuning**
   - Reduced `PREFETCH_FRAMES` from 48 frames down to 8 frames.
   - Reduced peak resident memory by 411 MB (52% reduction from 787 MB to 376 MB) and slashed pipeline queue latency by 92.4% (P50 from 15,060 ms to 1,150 ms).

3. **Phase 3: Recognition & Alignment Optimization**
   - Converted Laplacian variance computation in `vcount/align.py` from `CV_64F` to `CV_32F`.
   - Added fast mathematical quality pre-filtering in `vcount/pipeline.py` before `align_face` (`cv2.warpAffine`), skipping affine transformations for sub-threshold detections without affecting accuracy.
   - Implemented contiguous 2D vector caching for gallery embeddings in `vcount/recognition.py` (`_per_id_mat` and `_matrix`), eliminating repeated list-of-arrays stacking during cosine similarity matching.
   - Reused cosine similarity scores from `gallery.match` to eliminate redundant `similarity(tr.face_id, emb)` calls.

4. **Phase 4: SQLite WAL Mode, Atomic Writes & Crash Durability**
   - Configured SQLite with `PRAGMA journal_mode = WAL;`, `PRAGMA synchronous = NORMAL;`, and `PRAGMA busy_timeout = 5000;`.
   - Guaranteed atomic face crop image writes via temporary write and atomic rename (`os.replace`).
   - Ordered write pipeline: Face Crop $\rightarrow$ Database Commit $\rightarrow$ `events.jsonl` fsync $\rightarrow$ `events.log` flush, guaranteeing no orphaned database rows or missing face crops even across hard kills.
   - Enhanced `_reconcile_jsonl()` to reconstruct missing `events.jsonl` entries from committed database records after unexpected process crashes.
