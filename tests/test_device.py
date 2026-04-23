"""Tests for accelerator detection and ROCm compatibility setup."""

import os

from pura import device


def reset_device_state():
    device.get_rocm_gfx_arches.cache_clear()
    device._torch_build_info_subprocess.cache_clear()
    device._DEVICE_CACHE = None
    device._ENV_CONFIGURED = False
    device._ROCM_ENV_DIAGNOSTICS = None


def test_rocm_gfx_override_applied_for_compatible_torch_build(monkeypatch):
    reset_device_state()
    monkeypatch.delenv("HSA_OVERRIDE_GFX_VERSION", raising=False)
    monkeypatch.delenv("PURA_DISABLE_ROCM_GFX_OVERRIDE", raising=False)
    monkeypatch.setattr(device, "get_rocm_gfx_arches", lambda: ["gfx1103"])
    monkeypatch.setattr(
        device,
        "_torch_build_info_subprocess",
        lambda: {"hip": "6.1", "arch_list": ["gfx1030", "gfx1100"]},
    )

    diagnostics = device.configure_rocm_environment()

    assert diagnostics["override_applied"] is True
    assert diagnostics["override_value"] == "11.0.0"
    assert os.environ["HSA_OVERRIDE_GFX_VERSION"] == "11.0.0"


def test_rocm_gfx_override_not_applied_when_native_arch_exists(monkeypatch):
    reset_device_state()
    monkeypatch.delenv("HSA_OVERRIDE_GFX_VERSION", raising=False)
    monkeypatch.setattr(device, "get_rocm_gfx_arches", lambda: ["gfx1103"])
    monkeypatch.setattr(
        device,
        "_torch_build_info_subprocess",
        lambda: {"hip": "7.0", "arch_list": ["gfx1100", "gfx1103"]},
    )

    diagnostics = device.configure_rocm_environment()

    assert diagnostics["override_applied"] is False
    assert "HSA_OVERRIDE_GFX_VERSION" not in os.environ


def test_rocm_gfx_override_respects_user_env(monkeypatch):
    reset_device_state()
    monkeypatch.setenv("HSA_OVERRIDE_GFX_VERSION", "11.0.2")
    monkeypatch.setattr(device, "get_rocm_gfx_arches", lambda: ["gfx1103"])

    diagnostics = device.configure_rocm_environment()

    assert diagnostics["override_applied"] is False
    assert diagnostics["override_value"] == "11.0.2"
    assert os.environ["HSA_OVERRIDE_GFX_VERSION"] == "11.0.2"


def test_rocm_gfx_override_can_be_disabled(monkeypatch):
    reset_device_state()
    monkeypatch.delenv("HSA_OVERRIDE_GFX_VERSION", raising=False)
    monkeypatch.setenv("PURA_DISABLE_ROCM_GFX_OVERRIDE", "1")
    monkeypatch.setattr(device, "get_rocm_gfx_arches", lambda: ["gfx1103"])

    diagnostics = device.configure_rocm_environment()

    assert diagnostics["override_applied"] is False
    assert "HSA_OVERRIDE_GFX_VERSION" not in os.environ
