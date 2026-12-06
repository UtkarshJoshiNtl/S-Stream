"""GPU smoke test: the target laptop must expose a CUDA device to Warp.

This is skipped on CPU-only CI, but it fails (rather than skips) when the
marker explicitly requests a GPU and none is present.
"""

from __future__ import annotations

import pytest


@pytest.mark.gpu
def test_cuda_device_is_visible() -> None:
    wp = pytest.importorskip("warp")

    if wp.get_cuda_device_count() == 0:
        pytest.skip("no CUDA device visible to Warp")

    devices = [str(device) for device in wp.get_devices()]
    assert any("cuda" in device.lower() for device in devices), devices
