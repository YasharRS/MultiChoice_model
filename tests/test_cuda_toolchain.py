from pathlib import Path

from decision.cuda_toolchain import normalize_standard_flags, patch_cuda_makefile_template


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
