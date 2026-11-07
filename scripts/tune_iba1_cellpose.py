"""Isolated Cellpose grid worker. Receives no human labels."""

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path

import numpy as np
import torch
from cellpose import models


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--phase", choices=("development", "evaluation"), required=True)
    args = parser.parse_args()
    if importlib.metadata.version("cellpose") != "4.2.1.1":
        raise RuntimeError("requires Cellpose 4.2.1.1")
    job = json.loads((args.experiment / "cellpose-job.json").read_text())
    destination = args.experiment / "cellpose" / args.phase
    if destination.exists():
        raise FileExistsError(destination)
    if args.phase == "development":
        configurations = job["grid"]
    else:
        selection = json.loads((args.experiment / "cellpose-selection.json").read_text())
        if selection["frozen_sha256"] != digest(args.experiment / "frozen.json"):
            raise ValueError("selection provenance mismatch")
        configurations = [dict(selection["settings"], id="selected"),
                          {"id": "default", "flow_threshold": .4, "cellprob_threshold": 0}]
    destination.mkdir(parents=True)
    torch.set_num_threads(4)
    model = models.CellposeModel(gpu=torch.cuda.is_available(), pretrained_model="cpsam_v2")
    for row in job["samples"]:
        if row["split"] != args.phase:
            continue
        if digest(row["input_npy"]) != row["input_sha256"]:
            raise ValueError("input hash changed")
        image = np.load(row["input_npy"], allow_pickle=False)
        case = destination / row["id"]
        case.mkdir()
        for config in configurations:
            labels, _, _ = model.eval(image, batch_size=4, channel_axis=None, normalize=True,
                                     flow_threshold=config["flow_threshold"],
                                     cellprob_threshold=config["cellprob_threshold"], min_size=15)
            np.save(case / f"{config['id']}.npy", labels)
            print(row["id"], config["id"], int(labels.max()), flush=True)
    (destination / "environment.json").write_text(json.dumps({
        "weights_sha256": digest(model.pretrained_model),
        "model": "cpsam_v2", "configurations": configurations,
        "versions": {p: importlib.metadata.version(p)
                     for p in ("cellpose", "torch", "torchvision")},
        "common_settings": {"normalize": True, "min_size": 15, "batch_size": 4},
        "gpu": torch.cuda.is_available(),
    }, indent=2))


if __name__ == "__main__":
    main()
