"""Portable project-local MSVC & Windows SDK environment loader."""

from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path

_DEFAULT_MSVC_DIR = Path(__file__).resolve().parent / "msvc"
_DEFAULT_LEVEL_ZERO_DIR = Path(__file__).resolve().parent / "level_zero"


def _latest_subdir(parent: Path) -> Path | None:
    if not parent.is_dir():
        return None
    dirs = sorted((p for p in parent.iterdir() if p.is_dir()), key=lambda p: p.name)
    return dirs[-1] if dirs else None


def _prepend_env_paths(var_name: str, entries: list[Path]) -> None:
    valid = [str(p) for p in entries if p.is_dir()]
    if not valid:
        return

    existing_raw = os.environ.get(var_name, "")
    existing = [p for p in existing_raw.split(os.pathsep) if p]

    seen: set[str] = set()
    merged: list[str] = []
    for item in [*valid, *existing]:
        norm = os.path.normcase(os.path.normpath(item))
        if norm not in seen:
            seen.add(norm)
            merged.append(item)

    os.environ[var_name] = os.pathsep.join(merged)


def setup_portable_level_zero(level_zero_dir: Path | str | None = None) -> bool:
    """Point ``LEVEL_ZERO_V1_SDK_PATH`` at the project-local ``level_zero/`` SDK."""
    root = (
        Path(level_zero_dir)
        if level_zero_dir is not None
        else _DEFAULT_LEVEL_ZERO_DIR
    )
    has_header = (root / "include" / "level_zero" / "ze_api.h").is_file()
    has_lib = (root / "lib" / "ze_loader.lib").is_file()
    if not (has_header and has_lib):
        return False

    os.environ.setdefault("LEVEL_ZERO_V1_SDK_PATH", str(root))
    return True


def setup_portable_msvc(
    msvc_dir: Path | str | None = None,
    *,
    host: str = "x64",
    target: str = "x64",
    strict: bool = False,
    level_zero_dir: Path | str | None = None,
) -> bool:
    """Inject project-local portable MSVC and Windows SDK paths into ``os.environ``.

    Also configures ``LEVEL_ZERO_V1_SDK_PATH`` if a project-local ``level_zero/``
    SDK is present, and leaves ``CXX`` unset so Windows ``PATH`` resolution yields
    ``cl.EXE`` (required by both ``torch._inductor`` and ``triton.runtime.build``).
    """
    if sys.platform != "win32":
        return False

    setup_portable_level_zero(level_zero_dir)

    root = Path(msvc_dir) if msvc_dir is not None else _DEFAULT_MSVC_DIR
    vc_root = _latest_subdir(root / "VC" / "Tools" / "MSVC")
    sdk_root = root / "Windows Kits" / "10"
    sdk_bin_ver = _latest_subdir(sdk_root / "bin")
    sdk_inc_ver = _latest_subdir(sdk_root / "Include")
    sdk_lib_ver = _latest_subdir(sdk_root / "Lib")

    cl_exe = (
        vc_root / "bin" / f"Host{host}" / target / "cl.exe"
        if vc_root is not None
        else None
    )

    if (
        vc_root is None
        or cl_exe is None
        or not cl_exe.is_file()
        or sdk_bin_ver is None
        or sdk_inc_ver is None
        or sdk_lib_ver is None
    ):
        msg = (
            f"Portable MSVC toolchain not found under '{root}'. "
            "Run: uv run portable-msvc.py --accept-license --target=x64"
        )
        if strict:
            raise FileNotFoundError(msg)
        warnings.warn(msg, RuntimeWarning, stacklevel=2)
        return False

    msvcv = vc_root.name
    sdkv = sdk_inc_ver.name

    _prepend_env_paths(
        "PATH",
        [
            vc_root / "bin" / f"Host{host}" / target,
            sdk_root / "bin" / sdk_bin_ver.name / host,
            sdk_root / "bin" / sdk_bin_ver.name / host / "ucrt",
        ],
    )
    _prepend_env_paths(
        "INCLUDE",
        [
            vc_root / "include",
            sdk_root / "Include" / sdkv / "ucrt",
            sdk_root / "Include" / sdkv / "shared",
            sdk_root / "Include" / sdkv / "um",
            sdk_root / "Include" / sdkv / "winrt",
            sdk_root / "Include" / sdkv / "cppwinrt",
        ],
    )
    _prepend_env_paths(
        "LIB",
        [
            vc_root / "lib" / target,
            sdk_root / "Lib" / sdk_lib_ver.name / "ucrt" / target,
            sdk_root / "Lib" / sdk_lib_ver.name / "um" / target,
        ],
    )

    os.environ["VSCMD_ARG_HOST_ARCH"] = host
    os.environ["VSCMD_ARG_TGT_ARCH"] = target
    os.environ["VCToolsVersion"] = msvcv
    os.environ["WindowsSDKVersion"] = f"{sdkv}\\"
    os.environ["VCToolsInstallDir"] = f"{vc_root}\\"
    os.environ["WindowsSdkBinPath"] = f"{sdk_root / 'bin'}\\"
    os.environ.setdefault("DISTUTILS_USE_SDK", "1")
    os.environ.setdefault("MSSdk", "1")

    return True
