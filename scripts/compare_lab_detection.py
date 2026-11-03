"""Generate repeatable unvalidated baseline/candidate review material from local ND2s."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile
from skimage.segmentation import find_boundaries

from microscopy_benchmark.measurements import analyze_plane
from microscopy_benchmark.panels import AnalysisSettings, MarkerSettings, display_scale, load_panel
from microscopy_benchmark.volume_io import inspect_volume, read_plane


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-directory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    panel = load_panel(Path(__file__).resolve().parents[1] / "configs/panels/lab-provisional.json")
    settings = AnalysisSettings(
        nuclei_method="baseline",
        marker_settings={
            "Iba1": MarkerSettings(
                threshold_method="robust_otsu",
                detection_method="process_hysteresis",
                smoothing_sigma=0.6,
                background_sigma=12,
            ),
            "CD68": MarkerSettings(
                threshold_method="robust_otsu",
                detection_method="puncta_watershed",
                background_sigma=6,
                min_area=4,
            ),
            "MC1": MarkerSettings(
                detection_method="regional_smooth",
                background_sigma=20,
                threshold_method="robust_otsu",
            ),
        },
    )
    (args.output / "candidate-settings.json").write_text(settings.model_dump_json(indent=2))
    inventory, rows = [], []
    files = sorted(args.data_directory.glob("*.nd2"))
    if not files:
        raise ValueError("no ND2 files found")
    for index, path in enumerate(files):
        info = inspect_volume(path)
        z = info.sizes["Z"] // 2
        channels = {m.name: read_plane(path, channel=m.channel, z=z) for m in panel.markers}
        baseline = analyze_plane(
            channels, panel, AnalysisSettings(), pixel_size_um=info.pixel_size_um
        )
        candidate = analyze_plane(channels, panel, settings, pixel_size_um=info.pixel_size_um)
        case = args.output / f"case-{index:02d}"
        case.mkdir()
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
                digest.update(chunk)
        inventory.append(
            {
                "case": case.name,
                "source": str(path),
                "z": z,
                "sha256": digest.hexdigest(),
                "reference_status": "absent; lab accuracy unverified",
            }
        )
        figure, axes = plt.subplots(4, 3, figsize=(12, 14))
        crop = np.s_[256:512, 256:512]
        for i, marker in enumerate(panel.markers):
            native = channels[marker.name]
            display = display_scale(native)[crop]
            tifffile.imwrite(case / f"channel-{i}-native.tif", native)
            axes[i, 0].imshow(display, cmap="gray", vmin=0, vmax=1)
            axes[i, 0].set_title(f"{marker.name}: native crop")
            for column, (method, result) in enumerate(
                (("baseline", baseline), ("candidate", candidate)), 1
            ):
                labels = result["masks"][marker.name]
                tifffile.imwrite(case / f"channel-{i}-{method}-labels.tif", labels)
                rgb = np.repeat(display[..., None], 3, axis=2)
                rgb[find_boundaries(labels[crop])] = (1, 0, 1)
                axes[i, column].imshow(rgb)
                axes[i, column].set_title(method)
                summary = next(row for row in result["summaries"] if row["marker"] == marker.name)
                rows.append(
                    {
                        "case": case.name,
                        "source": path.name,
                        "z": z,
                        "method": method,
                        "marker": marker.name,
                        "objects": summary["object_count"],
                        "positive_fraction": summary["positive_fraction"],
                    }
                )
            for axis in axes[i]:
                axis.set_axis_off()
        figure.suptitle(
            f"{path.name} / Z={z} / x,y=256:512\n"
            "Candidate comparison; no reviewed reference available"
        )
        figure.tight_layout(rect=(0, 0, 1, 0.95))
        figure.savefig(case / "comparison.png", dpi=130)
        plt.close(figure)
        print(f"Compared {path.name} at Z={z}", flush=True)
    pd.DataFrame(rows).to_csv(args.output / "method-differences.csv", index=False)
    pd.DataFrame(
        [
            {**item, "marker": m.name, "reviewer": "", "comments": "", "status": "unreviewed"}
            for item in inventory
            for m in panel.markers
        ]
    ).to_csv(args.output / "review.csv", index=False)
    (args.output / "inventory.json").write_text(json.dumps(inventory, indent=2))


if __name__ == "__main__":
    main()
