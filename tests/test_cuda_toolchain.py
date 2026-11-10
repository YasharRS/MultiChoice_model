from pathlib import Path

import pytest

from decision.cuda_toolchain import build_with_verified_standard, normalize_standard_flags, patch_cuda_makefile_template


def test_normalize_standard_flags_keeps_other_flags_and_sets_one_cxx17():
    flags = normalize_standard_flags(
        ["-O3", "-std=c++11", "-ffast-math", "--std", "c++14"]
    )
    assert flags == ["-O3", "-ffast-math", "-std=c++17"]


def test_patch_pinned_brian2cuda_makefile_is_narrow_and_idempotent(tmp_path: Path):
    template = tmp_path / "makefile"
    template.write_text(
        "NVCCFLAGS = -I. -std=c++11 {{gpu_arch_flags}}\n",
        encoding="utf-8",
    )
    first = patch_cuda_makefile_template(template)
    patched = template.read_text(encoding="utf-8")
    second = patch_cuda_makefile_template(template)

    assert first["changed"] is True
    assert second["changed"] is False
    assert patched.count("-std=c++17") == 1
    assert "-std=c++11" not in patched
    assert first["after_sha256"] == second["after_sha256"]


def test_verified_compile_intercepts_the_active_brian_device(tmp_path, monkeypatch):
    devices = pytest.importorskip("brian2.devices.device")

    class ConcreteDevice:
        calls = 0

        def compile_source(self, directory, compiler, debug, clean):
            self.calls += 1

        def build(self, directory, run):
            (Path(directory) / "makefile").write_text(self.flags, encoding="utf-8")
            self.compile_source(directory, "gcc", False, False)

    device = ConcreteDevice()
    proxy = devices.CurrentDeviceProxy()
    monkeypatch.setattr(devices, "active_device", device)
    device.flags = 'NVCCFLAGS = -std=c++17 -Xcompiler "-std=c++17"\n'
    proof = build_with_verified_standard(proxy, tmp_path, run=False)
    assert proof["passed"] is True and device.calls == 1
    assert "compile_source" not in vars(device) and "compile_source" not in vars(proxy)

    device.flags = 'NVCCFLAGS = -std=c++11 -Xcompiler "-std=c++17"\n'
    with pytest.raises(RuntimeError, match="must use C\\+\\+17"):
        build_with_verified_standard(proxy, tmp_path, run=False)
    assert device.calls == 1 and "compile_source" not in vars(device)

    monkeypatch.setattr(device, "build", lambda **kwargs: None)
    with pytest.raises(RuntimeError, match="verification did not run"):
        build_with_verified_standard(proxy, tmp_path, run=False)
    assert "compile_source" not in vars(device)
