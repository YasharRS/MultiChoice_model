"""Align Brian2/Brian2CUDA's host and device dialects with CUDA 13 CCCL."""

from __future__ import annotations

import hashlib
import importlib.metadata
import os
import re
import tempfile
from pathlib import Path


_STD_SWITCH = re.compile(r"^(?:--std|-std)(?:=.+)?$")
_STD_IN_TEXT = re.compile(r"(?<!\S)(?:--std|-std)(?:=\S+|\s+\S+)")
_CXX11 = "-std=c++11"
_CXX17 = "-std=c++17"


def remove_standard_flags(flags):
    """Remove complete standard switches without disturbing other compiler args."""
    result = []
    skip_next = False
    for raw in flags:
        flag = str(raw)
        if skip_next:
            skip_next = False
            continue
        if flag in ("-std", "--std"):
            skip_next = True
            continue
        if _STD_SWITCH.match(flag):
            continue
        result.append(flag)
    return result


def normalize_standard_flags(flags, standard=_CXX17):
    """Keep all caller flags except dialect switches, then set one final dialect."""
    return remove_standard_flags(flags) + [standard]


def _strip_environment_standard(name):
    raw = os.environ.get(name, "")
    cleaned = _STD_IN_TEXT.sub("", raw).strip()
    if cleaned:
        os.environ[name] = cleaned
    else:
        os.environ.pop(name, None)
    return cleaned


def patch_cuda_makefile_template(template_path):
    """Replace Brian2CUDA 1.0b1's hardcoded C++11 NVCC template dialect."""
    path = Path(template_path)
    original = path.read_text(encoding="utf-8")
    before = hashlib.sha256(original.encode("utf-8")).hexdigest()
    old_count = original.count(_CXX11)
    new_count = original.count(_CXX17)
    if old_count == 1 and new_count == 0:
        updated = original.replace(_CXX11, _CXX17, 1)
    elif old_count == 0 and new_count == 1:
        updated = original
    else:
        raise RuntimeError(
            "Unexpected Brian2CUDA makefile template; refusing an unverified patch"
        )
    if _CXX11 in updated or updated.count(_CXX17) != 1:
        raise RuntimeError("CUDA makefile template did not resolve to one C++17 switch")
    if updated != original:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", dir=path.parent,
            prefix=path.name + ".", suffix=".tmp", delete=False
        ) as stream:
            temporary = Path(stream.name)
            stream.write(updated)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    after = hashlib.sha256(updated.encode("utf-8")).hexdigest()
    return {"path": str(path), "before_sha256": before,
            "after_sha256": after, "changed": updated != original}


def inspect_generated_makefile(makefile_path):
    """Require matching C++17 dialects in NVCC and its host compiler flags."""
    path = Path(makefile_path)
    text = path.read_text(encoding="utf-8")
    lines = [line for line in text.splitlines() if line.startswith("NVCCFLAGS =")]
    if len(lines) != 1:
        raise RuntimeError("Generated CUDA Makefile has no unique NVCCFLAGS line")
    flags = lines[0]
    count17 = flags.count(_CXX17)
    count11 = flags.count(_CXX11)
    if count17 != 2 or count11 != 0:
        raise RuntimeError(
            "Generated CUDA Makefile must use C++17 for NVCC and host compiler; "
            f"found c++17={count17}, c++11={count11}"
        )
    return {
        "makefile_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "nvcc_cxx17_switches": count17,
        "cxx11_switches": count11,
        "passed": True,
    }


def build_with_verified_standard(device, directory, **build_kwargs):
    """Check the generated Makefile immediately before Brian2 invokes make."""
    if "directory" in build_kwargs:
        raise TypeError("Pass the build directory as the second argument only")
    from brian2.devices.device import CurrentDeviceProxy, get_device

    # br.device forwards attribute reads. Assigning to it shadows the method
    # on the proxy while the concrete build still invokes its own compiler.
    if isinstance(device, CurrentDeviceProxy):
        device = get_device()
    instance_override = "compile_source" in vars(device)
    original_compile = device.compile_source
    checks = {}

    def guarded_compile(build_directory, compiler, debug, clean):
        result = inspect_generated_makefile(Path(build_directory) / "makefile")
        checks.update(result)
        print("BRIAN2CUDA_GENERATED_MAKEFILE " + str(result), flush=True)
        return original_compile(build_directory, compiler, debug, clean)

    device.compile_source = guarded_compile
    try:
        device.build(directory=str(directory), **build_kwargs)
        if not checks:
            raise RuntimeError("Generated CUDA Makefile verification did not run")
        return dict(checks)
    finally:
        if instance_override:
            device.compile_source = original_compile
        else:
            del device.compile_source


def configure_brian2cuda(brain):
    """Set matching C++17 host/device flags before Brian2CUDA writes its Makefile.

    CUDA 13's bundled CCCL requires C++17. Brian2CUDA 1.0b1 hardcodes C++11 in
    its Unix makefile template, while Brian2 2.10.1 independently defaults the
    host compiler to C++11. Both sources must be aligned; an environment-only
    NVCC override leaves Brian's host flags untouched.
    """
    if importlib.metadata.version("brian2cuda") != "1.0b1":
        raise RuntimeError("This narrow makefile patch is validated only for Brian2CUDA 1.0b1")
    if importlib.metadata.version("brian2") != "2.10.1":
        raise RuntimeError("This narrow host-flag patch is validated only for Brian2 2.10.1")

    import brian2cuda

    package_root = Path(brian2cuda.__file__).resolve().parent
    template = patch_cuda_makefile_template(package_root / "templates" / "makefile")

    backend = brain.prefs.devices.cuda_standalone.cuda_backend
    nvcc_flags = [
        str(flag) for flag in backend.extra_compile_args_nvcc
        if str(flag) not in ("-use_fast_math", "--use_fast_math")
    ]
    backend.extra_compile_args_nvcc = remove_standard_flags(nvcc_flags)

    cpp = brain.prefs.codegen.cpp
    cpp.extra_compile_args_gcc = normalize_standard_flags(cpp.extra_compile_args_gcc)
    if cpp.extra_compile_args is not None:
        cpp.extra_compile_args = normalize_standard_flags(cpp.extra_compile_args)

    prepend = _strip_environment_standard("NVCC_PREPEND_FLAGS")
    append = _strip_environment_standard("NVCC_APPEND_FLAGS")
    result = {
        "schema": "brian2cuda_cxx17_configuration_v3",
        "brian2_version": "2.10.1",
        "brian2cuda_version": "1.0b1",
        "makefile_template": template,
        "extra_compile_args_nvcc": tuple(backend.extra_compile_args_nvcc),
        "host_compile_args_gcc": tuple(cpp.extra_compile_args_gcc),
        "host_compile_args_override": (
            None if cpp.extra_compile_args is None
            else tuple(cpp.extra_compile_args)
        ),
        "nvcc_prepend_flags": prepend,
        "nvcc_append_flags": append,
    }
    print(
        "Brian2CUDA C++17 configured: patched pinned makefile template and "
        "aligned Brian host flags; template_sha256=" + template["after_sha256"],
        flush=True,
    )
    return result
