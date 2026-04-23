"""
Compute device detection for Pura.

The important detail for ROCm is that `torch.cuda.is_available()` only tells us
that PyTorch can see a HIP device. It does not prove that the installed PyTorch
wheel contains kernels for the GPU ISA. Pura therefore configures known-safe ROCm
compatibility overrides before HIP initialisation and then runs a tiny tensor
operation before selecting the accelerator.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from functools import lru_cache
from typing import Any


# Some ROCm GPUs, especially RDNA3 APUs such as Radeon 780M (`gfx1103`), may be
# usable with PyTorch wheels that ship `gfx1100` kernels but do not list
# `gfx1103` yet. We only apply this when the installed torch build lacks native
# support and does include the compatible target.
ROCM_GFX_COMPATIBILITY_OVERRIDES: dict[str, tuple[str, str]] = {
    # actual ISA: (HSA_OVERRIDE_GFX_VERSION, compatible torch arch)
    "gfx1103": ("11.0.0", "gfx1100"),
}

_DEVICE_CACHE: dict[str, Any] | None = None
_ENV_CONFIGURED = False
_ROCM_ENV_DIAGNOSTICS: dict[str, Any] | None = None


def _env_flag_enabled(name: str) -> bool:
    value = os.environ.get(name, "")
    return value.lower() in {"1", "true", "yes", "on"}


def _rocminfo_command() -> str | None:
    """Return the rocminfo executable path if available."""
    return shutil.which("rocminfo") or ("/opt/rocm/bin/rocminfo" if os.path.exists("/opt/rocm/bin/rocminfo") else None)


@lru_cache(maxsize=1)
def get_rocm_gfx_arches() -> list[str]:
    """
    Return ROCm GPU ISA names reported by rocminfo, e.g. ["gfx1103"].

    This intentionally does not import torch so that callers can set ROCm
    environment variables before PyTorch/HIP initialises.
    """
    command = _rocminfo_command()
    if command is None:
        return []

    try:
        output = subprocess.check_output(
            [command],
            stderr=subprocess.STDOUT,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return []

    arches: list[str] = []
    for match in re.finditer(r"\bName:\s+(gfx[0-9a-zA-Z]+)\b", output):
        arch = match.group(1)
        if arch not in arches:
            arches.append(arch)
    return arches


@lru_cache(maxsize=1)
def _torch_build_info_subprocess() -> dict[str, Any] | None:
    """
    Inspect torch build metadata in a child process.

    Importing torch and querying `torch.cuda.get_arch_list()` can touch HIP
    state. We do it in a subprocess so the parent can still set
    HSA_OVERRIDE_GFX_VERSION before its own HIP runtime is initialised.
    """
    code = r'''
import json
try:
    import torch
    print(json.dumps({
        "torch": getattr(torch, "__version__", None),
        "cuda": getattr(torch.version, "cuda", None),
        "hip": getattr(torch.version, "hip", None),
        "arch_list": torch.cuda.get_arch_list() if hasattr(torch, "cuda") else [],
    }))
except Exception as exc:
    print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}))
'''
    try:
        result = subprocess.run(
            [sys.executable, "-c", code],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=20,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None

    for line in reversed(result.stdout.splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                return None
            return None if "error" in data else data
    return None


def _store_rocm_diagnostics(diagnostics: dict[str, Any]) -> dict[str, Any]:
    """Remember ROCm diagnostics so later calls report the original decision."""
    global _ROCM_ENV_DIAGNOSTICS
    _ROCM_ENV_DIAGNOSTICS = dict(diagnostics)
    return dict(diagnostics)


def configure_rocm_environment() -> dict[str, Any]:
    """
    Apply automatic ROCm compatibility configuration when needed.

    Returns diagnostic information. Respects:
    - HSA_OVERRIDE_GFX_VERSION: if already set, Pura leaves it alone.
    - PURA_DISABLE_ROCM_GFX_OVERRIDE=1: disables Pura's automatic override.
    """
    global _ENV_CONFIGURED

    if _ENV_CONFIGURED and _ROCM_ENV_DIAGNOSTICS is not None:
        diagnostics = dict(_ROCM_ENV_DIAGNOSTICS)
        diagnostics["override_value"] = os.environ.get("HSA_OVERRIDE_GFX_VERSION")
        return diagnostics

    arches = get_rocm_gfx_arches()
    diagnostics: dict[str, Any] = {
        "rocm_gfx": arches,
        "override_applied": False,
        "override_value": os.environ.get("HSA_OVERRIDE_GFX_VERSION"),
        "override_reason": None,
    }

    _ENV_CONFIGURED = True

    if os.environ.get("HSA_OVERRIDE_GFX_VERSION"):
        diagnostics["override_reason"] = "HSA_OVERRIDE_GFX_VERSION already set by user"
        return _store_rocm_diagnostics(diagnostics)

    if _env_flag_enabled("PURA_DISABLE_ROCM_GFX_OVERRIDE"):
        diagnostics["override_reason"] = "disabled by PURA_DISABLE_ROCM_GFX_OVERRIDE"
        return _store_rocm_diagnostics(diagnostics)

    if not arches:
        return _store_rocm_diagnostics(diagnostics)

    build_info = _torch_build_info_subprocess()
    if not build_info or not build_info.get("hip"):
        return _store_rocm_diagnostics(diagnostics)

    torch_arches = set(build_info.get("arch_list") or [])
    for arch in arches:
        override = ROCM_GFX_COMPATIBILITY_OVERRIDES.get(arch)
        if override is None:
            continue

        override_value, compatible_arch = override
        if arch not in torch_arches and compatible_arch in torch_arches:
            os.environ["HSA_OVERRIDE_GFX_VERSION"] = override_value
            diagnostics.update(
                {
                    "override_applied": True,
                    "override_value": override_value,
                    "override_reason": (
                        f"ROCm GPU {arch} is not in this PyTorch build, "
                        f"but compatible target {compatible_arch} is available"
                    ),
                }
            )
            return _store_rocm_diagnostics(diagnostics)

    return _store_rocm_diagnostics(diagnostics)


def _accelerator_failure_reason(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"


def _probe_torch_device() -> dict[str, Any]:
    """Probe torch and return a device info dictionary."""
    rocm_diagnostics = configure_rocm_environment()

    try:
        import torch
    except ImportError:
        return {
            "type": "cpu",
            "backend": "cpu",
            "device": "cpu",
            "name": "CPU",
            "count": 1,
            "usable": True,
            "reason": "torch is not installed",
            **rocm_diagnostics,
        }

    hip_version = getattr(torch.version, "hip", None)
    cuda_version = getattr(torch.version, "cuda", None)
    backend = "rocm" if hip_version else "cuda" if cuda_version else "cpu"

    try:
        if not torch.cuda.is_available():
            return {
                "type": "cpu",
                "backend": "cpu",
                "device": "cpu",
                "name": "CPU",
                "count": 1,
                "usable": True,
                "reason": "torch.cuda.is_available() returned False",
                "torch": getattr(torch, "__version__", None),
                "torch_hip": hip_version,
                "torch_cuda": cuda_version,
                **rocm_diagnostics,
            }

        name = torch.cuda.get_device_name(0)
        count = torch.cuda.device_count()

        # Prove the installed wheel can actually execute kernels on this GPU.
        # Some ROCm compatibility paths warn while correctly falling back from
        # hipBLASLt to hipBLAS; keep that implementation detail out of normal
        # CLI/test output.
        import warnings

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Attempting to use hipBLASLt.*")
            sample = torch.ones((4, 4), device="cuda")
            _ = sample @ sample
            torch.cuda.synchronize()

        return {
            "type": "cuda",  # transformers/torch still use the "cuda" device string for ROCm
            "backend": backend,
            "device": "cuda",
            "name": name,
            "count": count,
            "usable": True,
            "reason": None,
            "torch": getattr(torch, "__version__", None),
            "torch_hip": hip_version,
            "torch_cuda": cuda_version,
            **rocm_diagnostics,
        }
    except Exception as exc:  # pragma: no cover - depends on local GPU/runtime state
        return {
            "type": "cpu",
            "backend": "cpu",
            "device": "cpu",
            "name": "CPU",
            "count": 1,
            "usable": True,
            "reason": f"GPU probe failed: {_accelerator_failure_reason(exc)}",
            "gpu_backend": backend,
            "torch": getattr(torch, "__version__", None),
            "torch_hip": hip_version,
            "torch_cuda": cuda_version,
            **rocm_diagnostics,
        }


def get_device_info(refresh: bool = False) -> dict[str, Any]:
    """
    Return information about the selected inference device.

    The selected GPU is only reported when a real tensor operation succeeds;
    otherwise CPU is returned with a diagnostic `reason`.
    """
    global _DEVICE_CACHE
    if refresh or _DEVICE_CACHE is None:
        _DEVICE_CACHE = _probe_torch_device()
    return dict(_DEVICE_CACHE)


def get_device(refresh: bool = False) -> str:
    """Return the device string to pass to Hugging Face Transformers."""
    return str(get_device_info(refresh=refresh)["device"])
