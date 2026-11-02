"""Reproducibility metadata and atomic serialization."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import tensorflow as tf

from microscopy_benchmark.pretrained import verify_tensorflow_device


def environment_identity(environment: Mapping[str, object]) -> str:
    """Hash stable machine/package identity, excluding capture time and command."""
    stable = {key: value for key, value in environment.items()
              if key not in {"captured_at_utc", "command"}}
    return hashlib.sha256(json.dumps(
        stable, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")).hexdigest()


def capture_environment(execution_mode: Literal["cpu", "gpu"]) -> dict[str, object]:
    """Capture enough machine and package state to identify a benchmark run."""
    if execution_mode not in {"cpu", "gpu"}:
        raise ValueError(f"Unsupported execution mode: {execution_mode}")

    device_proof = verify_tensorflow_device(execution_mode)
    cpu_devices = device_proof["physical_devices"]["cpu"]
    gpu_devices = device_proof["physical_devices"]["gpu"]

    release = platform.release()
    return {
        "schema_version": 1,
        "captured_at_utc": datetime.now(UTC)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z"),
        "execution_mode": execution_mode,
        "command": list(sys.argv),
        "platform": {
            "system": platform.system(),
            "release": release,
            "machine": platform.machine(),
            "python_implementation": platform.python_implementation(),
        },
        "wsl": {
            "is_wsl": "microsoft" in release.lower() or "WSL_INTEROP" in os.environ,
            "kernel_release": release,
            "distribution": _linux_distribution(),
        },
        "hardware": {
            "cpu_model": _cpu_model(),
            "gpu_devices": gpu_devices,
            "nvidia_smi": _nvidia_smi(),
        },
        "versions": {
            "python": platform.python_version(),
            "tensorflow": tf.__version__,
            "stardist": importlib.metadata.version("stardist"),
        },
        "model": device_proof["model"],
        "device_verification": device_proof["verification"],
        "packages": _package_versions(),
        "tensorflow_devices": {"cpu": cpu_devices, "gpu": gpu_devices},
    }


def write_json_atomic(path: Path, payload: Mapping[str, object]) -> None:
    """Write canonical JSON and atomically promote it into place."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            prefix=f".{path.name}.",
            suffix=".tmp",
            dir=path.parent,
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _tensorflow_device_names(device_type: str) -> list[str]:
    return [
        str(getattr(device, "name", device))
        for device in tf.config.list_physical_devices(device_type)
    ]


def _package_versions() -> dict[str, str]:
    packages: dict[str, str] = {}
    for distribution in importlib.metadata.distributions():
        name = distribution.metadata.get("Name")
        if name:
            packages[name.lower().replace("_", "-")] = distribution.version
    return dict(sorted(packages.items()))


def _linux_distribution() -> str:
    os_release = Path("/etc/os-release")
    if not os_release.exists():
        return "unavailable"
    fields: dict[str, str] = {}
    for line in os_release.read_text(encoding="utf-8").splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            fields[key] = value.strip().strip('"')
    return fields.get("PRETTY_NAME", fields.get("NAME", "unavailable"))


def _cpu_model() -> str:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.lower().startswith("model name") and ":" in line:
                return line.split(":", 1)[1].strip()
    return platform.processor() or "unavailable"


def _nvidia_smi() -> dict[str, object]:
    try:
        summary = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
            check=True,
            capture_output=True,
            text=True,
            timeout=15,
        )
        details = subprocess.run(
            ["nvidia-smi"], check=True, capture_output=True, text=True, timeout=15
        )
    except (FileNotFoundError, subprocess.SubprocessError) as error:
        return {
            "available": False,
            "driver_version": None,
            "cuda_version": None,
            "error": str(error),
        }

    rows = [row.strip() for row in summary.stdout.splitlines() if row.strip()]
    driver_version = rows[0].rsplit(",", 1)[-1].strip() if rows else None
    cuda_match = re.search(r"CUDA(?: UMD)? Version:\s*([0-9.]+)", details.stdout)
    return {
        "available": True,
        "driver_version": driver_version,
        "cuda_version": cuda_match.group(1) if cuda_match else None,
        "gpus": rows,
        "raw": details.stdout,
    }
