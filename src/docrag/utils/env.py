"""Environment profile detection (Phase 0).

Writes ``results/env.json`` so every committed result can be traced to the hardware and
software profile that produced it.
"""

from __future__ import annotations

import json
import platform
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from docrag.config import REPO_ROOT


def _run(cmd: list[str], timeout: float = 20.0) -> str | None:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
        return out.stdout.strip() if out.returncode == 0 else None
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None


def detect_gpu() -> dict[str, Any]:
    info: dict[str, Any] = {"present": False}
    out = _run(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,memory.free,driver_version",
            "--format=csv,noheader,nounits",
        ]
    )
    if out:
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        if len(parts) >= 4:
            info.update(
                present=True,
                name=parts[0],
                vram_total_mb=int(float(parts[1])),
                vram_free_mb=int(float(parts[2])),
                driver=parts[3],
            )
    try:
        import torch

        info["torch_version"] = torch.__version__
        info["torch_cuda_available"] = bool(torch.cuda.is_available())
        info["torch_cuda_version"] = getattr(torch.version, "cuda", None)
    except Exception as e:
        info["torch_error"] = str(e)
    return info


def detect_docker() -> dict[str, Any]:
    exe = shutil.which("docker")
    if not exe:
        return {"available": False}
    version = _run(["docker", "--version"])
    daemon = _run(["docker", "info", "--format", "{{.ServerVersion}}"])
    return {"available": True, "version": version, "daemon_running": daemon is not None}


def detect_memory() -> dict[str, Any]:
    try:
        if sys.platform == "win32":
            import ctypes

            class MemStatus(ctypes.Structure):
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

            stat = MemStatus()
            stat.dwLength = ctypes.sizeof(MemStatus)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
            return {
                "total_gb": round(stat.ullTotalPhys / 1024**3, 2),
                "available_gb": round(stat.ullAvailPhys / 1024**3, 2),
            }
        import os

        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        return {"total_gb": round(pages * page_size / 1024**3, 2)}
    except Exception as e:
        return {"error": str(e)}


def detect_env() -> dict[str, Any]:
    disk = shutil.disk_usage(REPO_ROOT)
    gpu = detect_gpu()
    usable_cuda = bool(gpu.get("torch_cuda_available")) and gpu.get("vram_total_mb", 0) >= 6000
    profile = "cuda" if usable_cuda else "cpu_api"
    return {
        "detected_at": datetime.now(UTC).isoformat(),
        "profile": profile,
        "profile_description": {
            "cuda": "Local GPU with >=6GB VRAM: local ColQwen/BGE-M3 inference.",
            "cpu_api": "CPU-only for local models (BGE-M3, reranker, ColSmol on a reduced subset); "
            "API models for VLM/LLM. Pipeline B restricted via vision.max_docs.",
        }[profile],
        "os": f"{platform.system()} {platform.release()} ({platform.version()})",
        "python": platform.python_version(),
        "python_executable": sys.executable,
        "cpu": {"model": platform.processor(), "logical_cores": _cpu_count()},
        "memory": detect_memory(),
        "gpu": gpu,
        "docker": detect_docker(),
        "disk": {
            "total_gb": round(disk.total / 1024**3, 1),
            "free_gb": round(disk.free / 1024**3, 1),
            "enough_for_plan": disk.free / 1024**3 >= 40,
        },
        "tools": {
            "uv": _run(["uv", "--version"]),
            "git": _run(["git", "--version"]),
            "make": _run(["make", "--version"]) is not None,
        },
    }


def _cpu_count() -> int:
    import os

    return os.cpu_count() or 1


def write_env_json(path: Path | None = None) -> Path:
    path = path or (REPO_ROOT / "results" / "env.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(detect_env(), indent=2), encoding="utf-8")
    return path
