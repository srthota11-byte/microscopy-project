"""Pinned, isolated Cellpose inference. No access to reference annotations."""

import hashlib
import importlib.metadata
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from cellpose import models


def main():
    if importlib.metadata.version("cellpose") != "4.2.1.1":
        raise RuntimeError("This worker requires Cellpose 4.2.1.1")
    cases_path = Path(sys.argv[1])
    cases = [Path(path) for path in json.loads(cases_path.read_text())]
    torch.set_num_threads(4)
    gpu = torch.cuda.is_available()
    model = models.CellposeModel(gpu=gpu, pretrained_model="cpsam_v2")
    times = {}
    for case in cases:
        image = np.load(case / "input.npy", allow_pickle=False)
        if image.ndim != 2 or not np.isfinite(image).all():
            raise ValueError("worker requires finite 2D images")
        start = time.perf_counter()
        masks, _, _ = model.eval(image, batch_size=4, channel_axis=None,
                                 flow_threshold=.4, cellprob_threshold=0, min_size=15)
        if gpu:
            torch.cuda.synchronize()
        times[case.name] = time.perf_counter() - start
        np.save(case / "cellpose.npy", masks)
        print(f"{case.name}: {times[case.name]:.1f}s", flush=True)
    weights = Path(model.pretrained_model)
    digest = hashlib.sha256()
    with weights.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    payload = {
        "model": "cpsam_v2", "weights_sha256": digest.hexdigest(),
        "weights_path": str(weights), "gpu": gpu,
        "device": torch.cuda.get_device_name() if gpu else "cpu",
        "versions": {p: importlib.metadata.version(p)
                     for p in ("cellpose", "torch", "torchvision")},
        "settings": {"batch_size": 4, "flow_threshold": .4, "cellprob_threshold": 0,
                     "min_size": 15, "channel_axis": None, "normalize": True},
        "seconds_by_case": times,
    }
    (cases_path.parent / "cellpose-environment.json").write_text(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
