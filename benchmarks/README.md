# Evaluation protocol

Record model/package digest, hardware, backend versions, dtype, shapes, warmup, repetitions and concurrency. Separate preprocessing, encoder, fusion and task-head timing. Report quality and coverage alongside latency, throughput and peak memory.

Faults: missing modalities, stale timestamps, all-empty input, invalid shape, NaN/Inf, oversized data and model-version mismatch. Compare full input, supported missing subsets and simple baselines. No performance results exist yet.
