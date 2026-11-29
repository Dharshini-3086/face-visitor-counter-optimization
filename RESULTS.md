# Optimization Benchmark Results & Verification Scorecard

## 1. Test Environment

- **Platform:** Windows 11
- **Python:** 3.12
- **Inference:** ONNX Runtime CPU execution
- **Computer:** Local Windows machine (exact CPU model and installed RAM not recorded)
- **Benchmark video:** `record_20250620_184302.mp4`
- **Evaluation command:**

```cmd
python run.py --source data/record_20250620_184302.mp4 --config config.json --out out/
```

## 2. Observed Benchmark Results

The following figures are taken from the actual run's terminal output and `out/metrics.json`.

| Metric | Observed result |
|---|---:|
| Frames read | 1,502 |
| Frames processed | 1,502 |
| Wall time | 232.52 seconds |
| Throughput | 6.46 FPS |
| P50 latency | 1,608.2 ms |
| P95 latency | 1,823.1 ms |
| Maximum latency | 2,178.3 ms |
| Unique visitors detected | 1 |

The video was processed to completion. All 1,502 frames were read and processed.

## 3. Event Output Verification

The run generated two event records for one detected visitor.

| Event | Face ID | Video timestamp |
|---|---:|---:|
| Entry | 1 | 36.19 s |
| Exit | 1 | 42.18 s |

The generated output included:

- `events.jsonl`
- `events.log`
- `metrics.json`
- `visitors.db`
- One entry face crop
- One exit face crop

The entry and exit records and their corresponding crop files were inspected in the generated output directory.

The JSONL records contained the face ID, event type, video timestamp, bounding box, and crop path.

**Verification scope:** The presence and contents of the event records and crop files were checked. A separate database query and automated end-to-end consistency audit have not been independently documented here.

## 4. Implemented Optimization Areas

The following optimization areas are present in the project implementation. Their individual performance contributions have not been independently isolated in this report.

### Phase 1: YOLO Detection Engine and Thread Configuration

- Reuse of the ONNX Runtime inference session rather than repeatedly creating sessions.
- Configuration of ONNX Runtime intra-op and inter-op threading.
- Use of ONNX Runtime graph optimizations.
- Confidence filtering before sigmoid calculations.

### Phase 2: Memory and Prefetch Queue

- Reduction of the frame prefetch queue size.
- Tuning of frame buffering to reduce unnecessary memory usage and queued-frame latency.

### Phase 3: Recognition and Alignment

- Use of 32-bit floating-point Laplacian calculations.
- Quality filtering before face alignment operations.
- Caching of gallery embedding matrices.
- Reuse of cosine similarity results to avoid redundant calculations.

### Phase 4: Storage and Event Durability

- SQLite Write-Ahead Logging configuration.
- Atomic face crop file writes.
- Event reconciliation logic for JSONL output.
- Improved handling of event persistence and recovery.

These are implementation-level changes. Their full crash-recovery guarantees and individual speed or memory improvements still require independent evaluation.

## 5. Tests Not Independently Verified

The following results were reported during development but are not included as verified benchmark results:

- The claimed 2.48×–2.56× throughput improvement.
- The claimed 52% peak memory reduction.
- The claimed 92% latency reduction.
- Multi-video generalization scorecards.
- Hard process termination and crash-recovery PASS results using `--kill-after`.
- A complete automated audit proving consistency across every database row, log record, JSONL record, and crop.

These claims should only be treated as verified after reviewing the corresponding evaluation outputs and test artifacts.

## 6. Reproducibility

To reproduce the observed benchmark:

```cmd
python run.py --source data/record_20250620_184302.mp4 --config config.json --out out/
```

The output metrics are written to `out/metrics.json`.

For a more comprehensive evaluation, use the project's evaluation script:

```cmd
python eval.py --source data/record_20250620_184302.mp4 --config config.json --out eval_out/
```

Record the actual terminal output and generated scorecard when comparing future runs.

## 7. Summary

The optimized project successfully processed the 1,502-frame benchmark video at an observed throughput of 6.46 FPS on the test machine.

The run generated one visitor's entry and exit events, corresponding face crops, event logs, metrics, and a SQLite database.

The project includes detection, recognition, tracking, prefetch, and storage optimizations. Further controlled baseline comparisons, multi-video evaluations, hardware measurements, and crash-recovery tests are needed before making quantitative performance or durability claims.
