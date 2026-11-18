"""Print (or return) a reproducibility snapshot of the current environment."""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
from importlib import metadata
from typing import Any

import legalsum
from legalsum.paths import REPO_ROOT

TRACKED_PACKAGES = (
    "legalsum",
    "numpy",
    "pandas",
    "pydantic",
    "pyyaml",
    "mlflow",
    "rank-bm25",
    "datasketch",
    "torch",
    "transformers",
    "accelerate",
    "peft",
    "trl",
    "bitsandbytes",
    "optuna",
    "pytest",
    "hypothesis",
)


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, timeout=10, check=True
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip()


def _total_ram_gb() -> float | None:
    try:
        if sys.platform == "win32":
            import ctypes

            class _MemStatus(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MemStatus()
            stat.dwLength = ctypes.sizeof(_MemStatus)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
            return round(stat.ullTotalPhys / 1024**3, 1)
        return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024**3, 1)
    except (AttributeError, OSError, ValueError):
        return None


def _accelerator() -> dict[str, Any]:
    try:
        import torch
    except ImportError:
        return {"torch": None, "cuda_available": False}
    info: dict[str, Any] = {"torch": torch.__version__, "cuda_available": torch.cuda.is_available()}
    if info["cuda_available"]:
        info["cuda_version"] = torch.version.cuda
        info["devices"] = [
            {
                "name": torch.cuda.get_device_name(i),
                "vram_gb": round(torch.cuda.get_device_properties(i).total_memory / 1024**3, 1),
            }
            for i in range(torch.cuda.device_count())
        ]
    return info


def collect() -> dict[str, Any]:
    packages = {}
    for name in TRACKED_PACKAGES:
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    # Source checkouts on sys.path (no installed dist-info) still report the code version.
    packages["legalsum"] = packages["legalsum"] or legalsum.__version__
    status = _git("status", "--porcelain", "--untracked-files=no")
    return {
        "python": sys.version.split()[0],
        "implementation": platform.python_implementation(),
        "os": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or None,
        "logical_cpus": os.cpu_count(),
        "ram_gb": _total_ram_gb(),
        "accelerator": _accelerator(),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": None if status is None else bool(status),
        "packages": packages,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="emit JSON instead of text")
    args = parser.parse_args(argv)
    report = collect()
    if args.json:
        print(json.dumps(report, indent=2))
        return 0
    for key, value in report.items():
        if key == "packages":
            print("packages:")
            for pkg, ver in value.items():
                print(f"  {pkg:<14} {ver or '-'}")
        else:
            print(f"{key:<15} {value}")
    if not report["accelerator"]["cuda_available"]:
        print("\nnote: no CUDA device - QLoRA training (Track A) must run on a GPU machine.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
