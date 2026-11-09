"""Run the local experimental detectors on one pair of native 2D channels."""

import importlib.metadata
import json
import sys
from pathlib import Path

import numpy as np
import torch
from cellpose import models
from iba1_point_network import PointNet, tiled_scores


def main(job):
    configs = json.loads((job / "models.json").read_text(encoding="utf-8"))
    versions = {name: importlib.metadata.version(name)
                for name in ("cellpose", "torch", "torchvision")}
    dapi_config = configs["DAPI"]
    if versions["cellpose"] != dapi_config["cellpose_version"]:
        raise RuntimeError(f"Requires Cellpose {dapi_config['cellpose_version']}")
    torch.set_num_threads(4)
    gpu = torch.cuda.is_available()
    device = torch.device("cuda" if gpu else "cpu")
    dapi = np.load(job / "DAPI.npy", allow_pickle=False)
    cellpose = models.CellposeModel(gpu=gpu, pretrained_model=dapi_config["weights_path"])
    labels, _, _ = cellpose.eval(dapi, channel_axis=None, **dapi_config["inference"])
    np.save(job / "dapi-labels.npy", labels)
    dapi_device = str(cellpose.device)
    del cellpose

    iba1 = np.load(job / "Iba1.npy", allow_pickle=False)
    iba1_config = configs["Iba1"]
    detector = PointNet(pretrained=False).to(device)
    detector.load_state_dict(
        torch.load(iba1_config["weights_path"], map_location=device, weights_only=True)
    )
    scores = tiled_scores(
        detector, iba1, device, size=iba1_config["tile_size"], stride=iba1_config["tile_stride"]
    )
    np.save(job / "iba1-heatmap.npy", scores)
    (job / "environment.json").write_text(json.dumps({
        "device": torch.cuda.get_device_name() if gpu else "CPU",
        "model_devices": {"DAPI": dapi_device, "Iba1": str(device)},
        "versions": versions,
    }), encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
