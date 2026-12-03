# Examples

`synthetic/train_export.py` trains two small tasks on generated paired numeric streams: classification and regression. The same trainable fusion API, model package format and native runtime execute both. No activity classes are hardcoded into the framework.

Run it with an installed export-enabled SDK. It refuses to overwrite existing output directories. The result includes normal, one-modality-missing and all-empty golden cases.

The data is synthetic and labels are functions of observed values. Metrics only exercise the engineering pipeline; they do not establish wearable activity accuracy, audio/video retrieval performance or real-world generalization.

Real continuous IMU classification and paired audio/video retrieval remain roadmap work pending dataset/license selection.
