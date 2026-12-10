"""Write a small synthetic fluorescence stack for the LabLens CPU demo."""

import argparse
from pathlib import Path

import numpy as np
import tifffile


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New OME-TIFF path")
    args = parser.parse_args()
    output = args.output.resolve()
    stack = np.zeros((3, 2, 64, 64), dtype=np.uint16)
    y, x = np.ogrid[:64, :64]
    centers_by_plane = (((20, 20),), ((20, 20), (44, 44), (20, 44)), ((20, 20), (44, 44)))
    for z, centers in enumerate(centers_by_plane):
        for cy, cx in centers:
            stack[z, 0][(y - cy) ** 2 + (x - cx) ** 2 <= 6**2] = 3000
        stack[z, 1, 16:24, 16:28] = (z + 2) * 500

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        tifffile.imwrite(
            stream,
            stack,
            ome=True,
            photometric="minisblack",
            metadata={
                "axes": "ZCYX",
                "Name": "LabLens synthetic demo",
                "PhysicalSizeX": 0.5,
                "PhysicalSizeXUnit": "µm",
                "PhysicalSizeY": 0.5,
                "PhysicalSizeYUnit": "µm",
                "PhysicalSizeZ": 1.0,
                "PhysicalSizeZUnit": "µm",
                "SignificantBits": 12,
                "Channel": {"Name": ["Synthetic nuclei (DAPI)", "Synthetic signal (Iba1)"]},
            },
        )
    print(output)


if __name__ == "__main__":
    main()
