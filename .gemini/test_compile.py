"""Minimal verification test for portable MSVC + torch.compile()."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from msvc_env import setup_portable_msvc

assert setup_portable_msvc(strict=True), "Failed to configure portable MSVC"

import torch
from torch._inductor import cpp_builder


def verify_compiler() -> None:
    cl_path = shutil.which("cl")
    assert cl_path is not None, "cl not found on PATH"
    assert Path(cl_path).is_relative_to(ROOT_DIR / "msvc"), (
        f"Expected portable cl inside {ROOT_DIR / 'msvc'}, got {cl_path}"
    )
    assert "cl.EXE" in cl_path, (
        f"Expected uppercase 'cl.EXE' for triton compatibility, got {cl_path}"
    )

    compiler = cpp_builder.get_cpp_compiler()
    proc = subprocess.run(
        [compiler, "/help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"cl /help failed: {proc.stderr}"
    print(f"[OK] Portable cl.exe: {cl_path}")


def verify_cpu_compile() -> None:
    def fn(x: torch.Tensor) -> torch.Tensor:
        return torch.sin(x) * 2.0 + 1.0

    compiled_fn = torch.compile(fn)
    x = torch.randn(16, dtype=torch.float32)
    ref = fn(x)
    out = compiled_fn(x)
    torch.testing.assert_close(out, ref)
    print("[OK] CPU torch.compile passed")


def verify_xpu_compile() -> None:
    if not torch.xpu.is_available():
        print("[SKIP] torch.xpu is not available")
        return

    def fn(x: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.gelu(x * 1.5 + 0.25)

    compiled_fn = torch.compile(fn)
    x = torch.randn(4, 64, device="xpu", dtype=torch.bfloat16)
    ref = fn(x)
    out = compiled_fn(x)
    torch.xpu.synchronize()
    torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-2)
    print("[OK] XPU torch.compile passed")


if __name__ == "__main__":
    verify_compiler()
    verify_cpu_compile()
    verify_xpu_compile()
