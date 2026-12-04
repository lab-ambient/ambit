"""Frozen paired-sensor study; no model weights or source data are committed."""

import argparse
import copy
import hashlib
import io
import json
import platform
import subprocess
import time
import urllib.request
import zipfile
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from ambit_sdk.export import export_package
from ambit_sdk.fusion import FusionModel
from torch import nn

ROOT = Path(__file__).resolve().parent
PROTOCOL = json.loads((ROOT / "protocol.json").read_text())


def digest(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def load_data(archive, cache):
    if not archive.exists():
        archive.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(PROTOCOL["archive_url"], timeout=60) as source:
            archive.write_bytes(source.read(200 * 1024**2))
    if digest(archive) != PROTOCOL["archive_sha256"]:
        raise ValueError("unexpected DSADS archive fingerprint")
    if cache.exists():
        data = np.load(cache, allow_pickle=False)
        return data["x"], data["y"], data["subjects"]
    windows, labels, subjects = [], [], []
    with zipfile.ZipFile(archive) as z:
        for activity in range(1, 20):
            for subject in range(1, 9):
                for segment in range(1, 61):
                    raw = np.loadtxt(
                        io.BytesIO(
                            z.read(
                                f"data/a{activity:02d}/p{subject}/s{segment:02d}.txt"
                            )
                        ),
                        delimiter=",",
                        dtype="f4",
                    )
                    if raw.shape != (125, 45) or not np.isfinite(raw).all():
                        raise ValueError("invalid DSADS window")
                    windows.append(raw.reshape(125, 5, 9).transpose(1, 0, 2))
                    labels.append(activity - 1)
                    subjects.append(subject)
    x, y, subjects = np.stack(windows), np.array(labels), np.array(subjects)
    np.savez_compressed(cache, x=x, y=y, subjects=subjects)
    return x, y, subjects


class ManualConcat(nn.Module):
    """Independent implementation with the same active parameters as SDK concat."""

    def __init__(self, sdk):
        super().__init__()
        self.projections = copy.deepcopy(sdk.projections)
        self.modality = nn.Parameter(sdk.modality.detach().clone())
        self.concat = copy.deepcopy(sdk.concat)
        self.hidden_dim, self.output_tokens = sdk.hidden_dim, sdk.output_tokens

    def forward(self, *streams):
        pieces, availability = [], []
        for i, projection in enumerate(self.projections):
            x, mask, _ = streams[3 * i : 3 * i + 3]
            clean = torch.where(mask[:, :, None], x, torch.zeros_like(x))
            z = projection(clean) + self.modality[i]
            z = torch.where(mask[:, :, None], z, torch.zeros_like(z))
            pooled = z.sum(1) / mask.sum(1, keepdim=True).clamp(min=1).to(z.dtype)
            present = mask.any(1)
            pieces.append(torch.cat([pooled, present[:, None].to(z.dtype)], -1))
            availability.append(present)
        valid = torch.stack(availability, 1).any(1)
        values = self.concat(torch.cat(pieces, -1)).reshape(
            -1, self.output_tokens, self.hidden_dim
        )
        return torch.where(
            valid[:, None, None], values, torch.zeros_like(values)
        ), valid


class SensorModel(nn.Module):
    def __init__(self, arm, mean, std):
        super().__init__()
        self.register_buffer("mean", torch.as_tensor(mean))
        self.register_buffer("std", torch.as_tensor(std))
        self.encoders = nn.ModuleList(
            nn.Sequential(
                nn.Conv1d(9, 24, 5, padding=2),
                nn.ReLU(),
                nn.Conv1d(24, 24, 3, padding=1),
                nn.ReLU(),
                nn.AvgPool1d(16, stride=16, ceil_mode=True, count_include_pad=False),
            )
            for _ in range(5)
        )
        strategy = arm.split("_")[1]
        sdk = FusionModel([24] * 5, hidden_dim=32, output_tokens=2, strategy=strategy)
        self.fusion = ManualConcat(sdk) if arm.startswith("manual") else sdk
        self.head = nn.Linear(32, 19)

    def forward(self, *inputs):
        streams = []
        for i, encoder in enumerate(self.encoders):
            raw, present = inputs[i * 2 : i * 2 + 2]
            x = (raw - self.mean[i]) / self.std[i]
            x = torch.where(present[:, :, None], x, torch.zeros_like(x))
            z = encoder(x.transpose(1, 2)).transpose(1, 2)
            mask = present.expand(-1, 8)
            streams.extend([z, mask, torch.ones_like(mask, dtype=z.dtype)])
        tokens, valid = self.fusion(*streams)
        values = self.head(tokens.mean(1))
        return torch.where(valid[:, None], values, torch.zeros_like(values)), valid


def inputs(x, mask):
    return OrderedDict(
        (key, value)
        for i, name in enumerate(PROTOCOL["streams"])
        for key, value in [(name, x[:, i]), (name + "_present", mask[:, i : i + 1])]
    )


def metrics(truth, predicted, valid):
    valid = np.asarray(valid, bool)
    matrix = np.zeros((19, 19), np.int64)
    np.add.at(matrix, (truth[valid], predicted[valid]), 1)
    support, count = matrix.sum(1), int(valid.sum())
    diagonal = matrix.diagonal()
    precision = diagonal / np.maximum(matrix.sum(0), 1)
    recall = diagonal / np.maximum(support, 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return {
        "samples": len(truth),
        "valid_samples": count,
        "coverage": float(valid.mean()),
        "accuracy": float(diagonal.sum() / count) if count else None,
        "macro_f1": float(f1.mean()) if count else None,
        "recall": recall.tolist() if count else None,
        "confusion_matrix": matrix.tolist(),
    }


def evaluate(model, x, y, std, noise=False, missing=()):
    predictions, validity, nonfinite, nonzero_empty = [], [], 0, 0
    noise_rng = torch.Generator().manual_seed(20261203)
    with torch.no_grad():
        for start in range(0, len(x), 128):
            window = x[start : start + 128].clone()
            if noise:
                window += (
                    torch.randn(window.shape, generator=noise_rng)
                    * torch.as_tensor(std)[None, :, None, :]
                    * 0.1
                )
            mask = torch.ones((len(window), 5), dtype=torch.bool)
            mask[:, list(missing)] = False
            # Finite train-mean placeholders, then graph-owned normalization/masking.
            for i in missing:
                window[:, i] = model.mean[i]
            values, valid = model(*inputs(window, mask).values())
            predictions.extend(values.argmax(1).tolist())
            validity.extend(valid.tolist())
            nonfinite += int((~torch.isfinite(values)).sum())
            nonzero_empty += int((values[~valid] != 0).sum())
    return dict(
        metrics(y, np.asarray(predictions), validity),
        nonfinite_outputs=nonfinite,
        nonzero_unavailable_outputs=nonzero_empty,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, default=Path("artifacts/dsads.zip"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--native", type=Path, default=Path("build/ambit"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(PROTOCOL["training"]["threads"])
    torch.use_deterministic_algorithms(True)
    x, y, subjects = load_data(args.archive, args.out / "data.npz")
    train = np.isin(subjects, PROTOCOL["subjects"]["train"])
    validation = np.isin(subjects, PROTOCOL["subjects"]["validation"])
    test = np.isin(subjects, PROTOCOL["subjects"]["test"])
    mean = x[train].mean(axis=(0, 2), dtype=np.float64).astype("f4")
    std = np.maximum(x[train].std(axis=(0, 2), dtype=np.float64), 1e-6).astype("f4")
    np.savez(args.out / "normalization.npz", mean=mean, std=std)
    result = {
        "protocol": PROTOCOL,
        "protocol_sha256": digest(ROOT / "protocol.json"),
        "source_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "environment": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
        },
        "data": {
            "archive_sha256": digest(args.archive),
            "normalization_sha256": digest(args.out / "normalization.npz"),
            "samples": {
                k: int(v.sum())
                for k, v in [
                    ("train", train),
                    ("validation", validation),
                    ("test", test),
                ]
            },
            "split_fingerprints": {
                k: hashlib.sha256(
                    x[v].tobytes() + y[v].tobytes() + subjects[v].tobytes()
                ).hexdigest()
                for k, v in [
                    ("train", train),
                    ("validation", validation),
                    ("test", test),
                ]
            },
        },
        "runs": [],
    }
    xt, yt = torch.from_numpy(x[train]), torch.from_numpy(y[train])
    config = PROTOCOL["training"]
    # Stage one: every final checkpoint is frozen before inspecting test outputs.
    for seed in PROTOCOL["seeds"]:
        for arm in PROTOCOL["arms"]:
            torch.manual_seed(seed)
            model = SensorModel(arm, mean, std)
            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=config["learning_rate"],
                weight_decay=config["weight_decay"],
            )
            order_rng, mask_rng = (
                torch.Generator().manual_seed(seed + 101),
                torch.Generator().manual_seed(seed + 202),
            )
            losses, start = [], time.perf_counter()
            active_parameters = set()
            model.train()
            for epoch in range(config["epochs"]):
                order, total, accepted = (
                    torch.randperm(len(xt), generator=order_rng),
                    0.0,
                    0,
                )
                for batch in order.split(config["batch_size"]):
                    mask = torch.ones((len(batch), 5), dtype=torch.bool)
                    if arm.endswith("dropout"):
                        mask = (
                            torch.rand((len(batch), 5), generator=mask_rng)
                            >= config["dropout_probability_per_stream"]
                        )
                    scores, valid = model(*inputs(xt[batch], mask).values())
                    if not valid.any():
                        continue
                    loss = nn.functional.cross_entropy(scores[valid], yt[batch][valid])
                    optimizer.zero_grad()
                    loss.backward()
                    active_parameters.update(
                        name
                        for name, p in model.named_parameters()
                        if p.grad is not None
                    )
                    optimizer.step()
                    total += loss.item() * int(valid.sum())
                    accepted += int(valid.sum())
                losses.append(total / accepted)
            folder = args.out / f"{arm}-seed-{seed}"
            folder.mkdir()
            torch.save(model.state_dict(), folder / "weights.pt")
            row = {
                "name": folder.name,
                "arm": arm,
                "seed": seed,
                "training_seconds": time.perf_counter() - start,
                "training_losses": losses,
                "parameters_total": sum(p.numel() for p in model.parameters()),
                "parameters_active": sum(
                    p.numel()
                    for name, p in model.named_parameters()
                    if name in active_parameters
                ),
                "weights_sha256": digest(folder / "weights.pt"),
            }
            result["runs"].append(row)
            save(args.out / "training.json", result)
            print("trained", row["name"], round(row["training_seconds"], 2), flush=True)
    result["training_record_sha256"] = digest(args.out / "training.json")
    xv, yv, xe, ye = (
        torch.from_numpy(x[validation]),
        y[validation],
        torch.from_numpy(x[test]),
        y[test],
    )
    for row in result["runs"]:
        model = SensorModel(row["arm"], mean, std)
        folder = args.out / row["name"]
        model.load_state_dict(torch.load(folder / "weights.pt", weights_only=True))
        model.eval()
        row["validation_clean"] = evaluate(model, xv, yv, std)
        scenarios = [("clean", (), False)] + [
            (f"missing_{name}", (i,), False)
            for i, name in enumerate(PROTOCOL["streams"])
        ]
        scenarios += [
            ("missing_arms", (1, 2), False),
            ("missing_legs", (3, 4), False),
            ("torso_only", (1, 2, 3, 4), False),
            ("all_empty", tuple(range(5)), False),
            ("noise_0.1", (), True),
        ]
        row["test"] = {
            name: evaluate(model, xe, ye, std, noise, missing)
            for name, missing, noise in scenarios
        }
        row["single_loss_mean_accuracy"] = float(
            np.mean(
                [
                    row["test"][f"missing_{name}"]["accuracy"]
                    for name in PROTOCOL["streams"]
                ]
            )
        )
        normal = inputs(xv[:1], torch.ones(1, 5, dtype=torch.bool))
        missing = inputs(xv[:1], torch.tensor([[True, False, False, True, True]]))
        empty = inputs(xv[:1], torch.zeros(1, 5, dtype=torch.bool))
        try:
            package = export_package(
                model,
                normal,
                folder / "package",
                name=row["name"],
                task={"type": "classification", "classes": 19, "dataset": "DSADS"},
                cases={"missing_arms": missing, "empty": empty},
                model_card=f"# {row['name']}\n\nExperimental DSADS model. Train subjects1-4; test7-8. No clinical validity.\n",
            )
            row["graph_sha256"] = digest(package / "pipeline.onnx")
            row["graph_bytes"] = (package / "pipeline.onnx").stat().st_size
            native = subprocess.run(
                [str(args.native.resolve()), "validate", str(package)],
                capture_output=True,
                check=False,
                text=True,
                timeout=60,
            )
            row["native_conformance"] = {
                "returncode": native.returncode,
                "stdout": native.stdout,
                "stderr": native.stderr,
            }
        except Exception as error:  # noqa: BLE001 - retain every export/backend failure in evidence
            row["export_error"] = f"{type(error).__name__}: {error}"
        save(args.out / "results.json", result)
        print(
            "tested",
            row["name"],
            row["test"]["clean"]["accuracy"],
            row["single_loss_mean_accuracy"],
            flush=True,
        )
    print("complete", args.out, flush=True)


if __name__ == "__main__":
    main()
