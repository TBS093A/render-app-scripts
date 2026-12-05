"""I/O: hardware inventory (PUT /self) and live metrics (heartbeat). GPUs via NVML, else nvidia-smi."""

from __future__ import annotations

import logging
import os
import platform
import shutil
import subprocess
from typing import Any

import psutil

from xgpu_agent.container import HostFacts

logger = logging.getLogger(__name__)


def _nvml_gpus() -> list[dict[str, Any]] | None:
    try:
        import pynvml  # nvidia-ml-py
    except ImportError:
        return None
    try:
        pynvml.nvmlInit()
    except Exception:  # no driver / no GPU
        return None
    try:
        gpus = []
        for index in range(pynvml.nvmlDeviceGetCount()):
            handle = pynvml.nvmlDeviceGetHandleByIndex(index)
            name = pynvml.nvmlDeviceGetName(handle)
            memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
            utilization = pynvml.nvmlDeviceGetUtilizationRates(handle)
            gpus.append(
                {
                    "index": index,
                    "name": name.decode() if isinstance(name, bytes) else str(name),
                    "memory": int(memory.total // (1024 * 1024)),  # MiB, the scheduler filters on it
                    "memory_used": int(memory.used // (1024 * 1024)),
                    "utilization": int(utilization.gpu),
                }
            )
        return gpus
    except Exception:
        logger.exception("NVML query failed")
        return None
    finally:
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass


def parse_nvidia_smi(output: str) -> list[dict[str, Any]]:
    """Parses ``--query-gpu=index,name,memory.total,memory.used,utilization.gpu --format=csv,noheader,nounits``."""
    gpus = []
    for line in output.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue

        def number(value: str) -> int | None:
            try:
                return int(float(value))
            except ValueError:  # "[N/A]"
                return None

        gpus.append(
            {
                "index": number(parts[0]),
                "name": parts[1],
                "memory": number(parts[2]) or 0,
                "memory_used": number(parts[3]) if len(parts) > 3 else None,
                "utilization": number(parts[4]) if len(parts) > 4 else None,
            }
        )
    return gpus


def _smi_gpus() -> list[dict[str, Any]] | None:
    if not shutil.which("nvidia-smi"):
        return None
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,memory.used,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True, text=True, timeout=15, check=True,
        )  # fmt: skip
    except (subprocess.SubprocessError, OSError):
        logger.exception("nvidia-smi failed")
        return None
    return parse_nvidia_smi(result.stdout)


def gpus() -> list[dict[str, Any]]:
    found = _nvml_gpus()
    if found is None:
        found = _smi_gpus()
    return found or []


def cpu() -> dict[str, Any]:
    frequency = psutil.cpu_freq()
    return {
        "model": platform.processor() or platform.machine(),
        "logical_cores": psutil.cpu_count(logical=True),
        "physical_cores": psutil.cpu_count(logical=False),
        "frequency_mhz": round(frequency.max or frequency.current) if frequency else None,
    }


def ram() -> str:
    return f"{round(psutil.virtual_memory().total / 1024**3, 1)}GB"


def inventory() -> dict[str, Any]:
    """Hardware for PUT /self."""
    return {"gpu": gpus(), "cpu": cpu(), "ram": ram()}


def host_facts() -> HostFacts:
    """What the container policy is derived from (slot limits, GPU access, container user)."""
    usable_cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    return HostFacts(
        cpus=usable_cpus,
        memory_mb=int(psutil.virtual_memory().total // (1024 * 1024)),
        gpu_count=len(gpus()),
        euid=os.geteuid(),
        egid=os.getegid(),
    )


def metrics(running: int) -> dict[str, Any]:
    memory = psutil.virtual_memory()
    return {
        "cpu_percent": psutil.cpu_percent(interval=None),
        "ram_percent": memory.percent,
        "running_attempts": running,
        "gpus": [
            {"index": g.get("index"), "utilization": g.get("utilization"), "memory_used": g.get("memory_used")}
            for g in gpus()
        ],
    }
