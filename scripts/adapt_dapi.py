"""One fixed adaptation experiment in the isolated Cellpose environment."""

import argparse
import hashlib
import importlib.metadata
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import tifffile
import torch
from cellpose import io, models, train


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if importlib.metadata.version("cellpose") != "4.2.1.1":
        raise RuntimeError("requires registered Cellpose 4.2.1.1")
    if not torch.cuda.is_available():
        raise RuntimeError("this adaptation experiment requires the verified CUDA GPU")
    args.output.mkdir(parents=True)
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    manifest = json.loads(args.manifest.read_text())
    rows = manifest["samples"]
    samples = {}
    for row in rows:
        arrays = []
        for key in ("image", "mask"):
            path = (args.root / row[key]).resolve()
            if not path.is_relative_to(args.root.resolve()) or digest(path) != row[f"{key}_sha256"]:
                raise ValueError("source path or hash mismatch")
            arrays.append(tifffile.imread(path))
        samples[row["id"]] = arrays
    training = [row for row in rows if row["split"] == "train"]
    validation = [row for row in rows if row["split"] == "validation"]
    evaluation = [row for row in rows if row["split"] in {"validation", "test"}]
    if any(row["reference_type"] != "instances" for row in training + validation):
        raise ValueError("training/instance validation requires author instance labels")
    config = {
        "initial_model": "cpsam_v2", "seed": 42, "n_epochs": 100,
        "learning_rate": 1e-5, "weight_decay": .1, "batch_size": 1,
        "min_train_masks": 1, "normalize": True, "rescale": False,
        "training_ids": [r["id"] for r in training],
        "validation_ids": [r["id"] for r in validation],
        "test_ids": [r["id"] for r in rows if r["split"] == "test"],
        "manifest_sha256": digest(args.manifest),
        "selection": "final fixed-epoch model; no checkpoint or test-score selection",
        "versions": {p: importlib.metadata.version(p)
                     for p in ("cellpose", "torch", "torchvision", "numpy")},
        "device": torch.cuda.get_device_name(),
        "inference": {"batch_size": 1, "channel_axis": None, "normalize": True,
                      "flow_threshold": .4, "cellprob_threshold": 0, "min_size": 15},
    }
    (args.output / "experiment.json").write_text(json.dumps(config, indent=2))
    io.logger_setup()
    model = models.CellposeModel(gpu=True, pretrained_model="cpsam_v2")
    config["initial_weights_sha256"] = digest(model.pretrained_model)

    def predict(name):
        for row in evaluation:
            case = args.output / row["id"]
            case.mkdir(exist_ok=True)
            labels, _, _ = model.eval(samples[row["id"]][0], batch_size=1,
                                      channel_axis=None, normalize=True,
                                      flow_threshold=.4, cellprob_threshold=0, min_size=15)
            tifffile.imwrite(case / f"{name}.tif", labels)

    predict("pretrained")
    started = time.perf_counter()
    model_path, train_loss, validation_loss = train.train_seg(
        model.net,
        train_data=[samples[r["id"]][0] for r in training],
        train_labels=[samples[r["id"]][1] for r in training],
        test_data=[samples[r["id"]][0] for r in validation],
        test_labels=[samples[r["id"]][1] for r in validation],
        n_epochs=100, batch_size=1, learning_rate=1e-5, weight_decay=.1,
        min_train_masks=1, normalize=True, rescale=False,
        save_path=args.output.resolve(), save_every=50, model_name="dapi-csrefiner-100epochs",
    )
    config["training_seconds"] = time.perf_counter() - started
    config["trained_weights_sha256"] = digest(model_path)
    config["model_path"] = str(model_path)
    config["peak_cuda_memory_bytes"] = torch.cuda.max_memory_allocated()
    # Only this pure-stdlib record formatter is shared with the main environment.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from microscopy_benchmark.training_records import format_losses

    (args.output / "losses.json").write_text(json.dumps(
        format_losses(train_loss, validation_loss), indent=2))
    predict("adapted")
    (args.output / "experiment.json").write_text(json.dumps(config, indent=2))
    (args.output / "COMPLETE").write_text("training and evaluation inference completed\n")
    print("Completed adaptation and frozen evaluation inference", flush=True)


if __name__ == "__main__":
    main()
