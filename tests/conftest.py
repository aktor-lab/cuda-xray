import pytest


@pytest.fixture(autouse=True)
def _disable_live_external_library_writeback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CUDA_XRAY_KLIB_WRITEBACK", "0")
