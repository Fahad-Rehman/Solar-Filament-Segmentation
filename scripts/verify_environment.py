#!/usr/bin/env python3
"""Report the Phase 0 execution environment and perform a real CUDA probe.

The verifier intentionally treats an inaccessible CUDA device as a limitation of
the current process context.  It never infers that the host has no GPU merely
because a container or sandbox cannot see one.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence


EXIT_OK = 0
EXIT_CUDA_REQUIRED_BUT_UNVERIFIED = 2
REPORT_SCHEMA_VERSION = 1
FOCUS_PACKAGES = (
    "numpy",
    "Pillow",
    "shapely",
    "pycocotools",
    "torch",
    "torchvision",
)


def _bytes(value: int | float) -> int:
    """Return a JSON-friendly integer byte count."""

    return int(value)


def _command_report(command: Sequence[str], timeout_seconds: float = 15.0) -> dict[str, Any]:
    """Run a read-only system command and capture a structured result."""

    result: dict[str, Any] = {"command": list(command)}
    try:
        completed = subprocess.run(
            list(command),
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
        )
    except FileNotFoundError:
        result.update(
            {
                "status": "command_not_found",
                "returncode": None,
                "stdout": "",
                "stderr": "",
            }
        )
    except subprocess.TimeoutExpired as exc:
        result.update(
            {
                "status": "timeout",
                "returncode": None,
                "stdout": exc.stdout or "",
                "stderr": exc.stderr or "",
            }
        )
    except OSError as exc:
        result.update(
            {
                "status": "execution_error",
                "returncode": None,
                "stdout": "",
                "stderr": f"{type(exc).__name__}: {exc}",
            }
        )
    else:
        result.update(
            {
                "status": "ok" if completed.returncode == 0 else "command_failed",
                "returncode": completed.returncode,
                "stdout": completed.stdout.strip(),
                "stderr": completed.stderr.strip(),
            }
        )
    return result


def _python_report() -> dict[str, Any]:
    return {
        "version": platform.python_version(),
        "version_info": list(sys.version_info[:5]),
        "implementation": platform.python_implementation(),
        "executable": sys.executable,
    }


def _os_report() -> dict[str, Any]:
    report: dict[str, Any] = {
        "system": platform.system(),
        "release": platform.release(),
        "version": platform.version(),
        "machine": platform.machine(),
        "platform": platform.platform(),
    }
    try:
        report["freedesktop"] = platform.freedesktop_os_release()
    except (AttributeError, OSError):
        report["freedesktop"] = None
    return report


def _package_report() -> dict[str, Any]:
    installed: dict[str, str] = {}
    for distribution in importlib.metadata.distributions():
        name = distribution.metadata.get("Name") or distribution.name
        if name:
            installed[str(name)] = distribution.version

    ordered = dict(sorted(installed.items(), key=lambda pair: pair[0].casefold()))
    focus: dict[str, str | None] = {}
    for package in FOCUS_PACKAGES:
        try:
            focus[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            focus[package] = None
    return {"count": len(ordered), "focus": focus, "installed": ordered}


def _disk_report(path: Path) -> dict[str, Any]:
    usage = shutil.disk_usage(path)
    return {
        "path": str(path.resolve()),
        "total_bytes": _bytes(usage.total),
        "used_bytes": _bytes(usage.used),
        "free_bytes": _bytes(usage.free),
    }


def _ram_report() -> dict[str, Any]:
    """Read physical-memory totals without requiring psutil."""

    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        values: dict[str, int] = {}
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            key, separator, remainder = line.partition(":")
            if not separator:
                continue
            parts = remainder.strip().split()
            if not parts:
                continue
            try:
                value = int(parts[0])
            except ValueError:
                continue
            multiplier = 1024 if len(parts) > 1 and parts[1].lower() == "kb" else 1
            values[key] = value * multiplier
        return {
            "status": "ok",
            "source": "/proc/meminfo",
            "total_bytes": values.get("MemTotal"),
            "available_bytes": values.get("MemAvailable"),
            "free_bytes": values.get("MemFree"),
        }

    try:
        page_size = os.sysconf("SC_PAGE_SIZE")
        page_count = os.sysconf("SC_PHYS_PAGES")
        available_pages = os.sysconf("SC_AVPHYS_PAGES")
    except (AttributeError, OSError, ValueError):
        return {
            "status": "unavailable_in_current_context",
            "source": None,
            "total_bytes": None,
            "available_bytes": None,
            "free_bytes": None,
        }
    return {
        "status": "ok",
        "source": "sysconf",
        "total_bytes": _bytes(page_size * page_count),
        "available_bytes": _bytes(page_size * available_pages),
        "free_bytes": None,
    }


def _nvidia_smi_report() -> dict[str, Any]:
    report = _command_report(
        (
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total,memory.free",
            "--format=csv,noheader,nounits",
        )
    )
    gpus: list[dict[str, Any]] = []
    if report["status"] == "ok":
        for line in report["stdout"].splitlines():
            parts = [part.strip() for part in line.split(",")]
            if len(parts) != 4:
                continue
            try:
                memory_total_mib: int | None = int(parts[2])
            except ValueError:
                memory_total_mib = None
            try:
                memory_free_mib: int | None = int(parts[3])
            except ValueError:
                memory_free_mib = None
            gpus.append(
                {
                    "name": parts[0],
                    "driver_version": parts[1],
                    "memory_total_mib": memory_total_mib,
                    "memory_free_mib": memory_free_mib,
                }
            )
    report["gpus"] = gpus
    report["scope_note"] = (
        "Failure or an empty GPU list describes only this execution context; "
        "it is not evidence that the host GPU is absent."
    )
    return report


def _nvcc_report() -> dict[str, Any]:
    report = _command_report(("nvcc", "--version"))
    report["scope_note"] = (
        "nvcc reports the local CUDA toolkit compiler, not the CUDA runtime bundled with PyTorch."
    )
    return report


def _load_torch() -> tuple[Any | None, dict[str, str] | None]:
    try:
        return importlib.import_module("torch"), None
    except ModuleNotFoundError as exc:
        if exc.name == "torch":
            return None, {
                "kind": "not_installed",
                "message": "PyTorch is not installed in the current Python environment.",
            }
        return None, {
            "kind": "import_error",
            "message": f"{type(exc).__name__}: {exc}",
        }
    except Exception as exc:  # PyTorch may fail while loading native libraries.
        return None, {
            "kind": "import_error",
            "message": f"{type(exc).__name__}: {exc}",
        }


def _pytorch_report(torch_module: Any | None, load_error: dict[str, str] | None) -> dict[str, Any]:
    if torch_module is None:
        return {
            "status": load_error["kind"] if load_error else "not_installed",
            "version": None,
            "cuda_build_version": None,
            "cudnn_version": None,
            "cuda_available_in_current_process": False,
            "cuda_device_count_in_current_process": 0,
            "message": load_error["message"] if load_error else "PyTorch is unavailable.",
        }

    try:
        cuda_available = bool(torch_module.cuda.is_available())
    except Exception:
        cuda_available = False
    try:
        device_count = int(torch_module.cuda.device_count())
    except Exception:
        device_count = 0
    try:
        cudnn_version = torch_module.backends.cudnn.version()
    except Exception:
        cudnn_version = None
    return {
        "status": "imported",
        "version": str(getattr(torch_module, "__version__", "unknown")),
        "cuda_build_version": getattr(getattr(torch_module, "version", None), "cuda", None),
        "cudnn_version": cudnn_version,
        "cuda_available_in_current_process": cuda_available,
        "cuda_device_count_in_current_process": device_count,
    }


def _context_unavailable(reason: str, message: str, **extra: Any) -> dict[str, Any]:
    result: dict[str, Any] = {
        "status": "context_unavailable",
        "reason": reason,
        "host_gpu_assessment": "not_determined",
        "message": message,
        "scope_note": (
            "This result applies only to the current execution context and does not establish "
            "that the host GPU is absent or unavailable from a normal host terminal."
        ),
    }
    result.update(extra)
    return result


def _cuda_memory_info(torch_module: Any, device: str) -> dict[str, Any]:
    """Return free/total CUDA memory without making it a probe prerequisite."""

    getter = getattr(torch_module.cuda, "mem_get_info", None)
    if not callable(getter):
        return {
            "status": "unsupported",
            "free_bytes": None,
            "total_bytes": None,
        }
    try:
        free_bytes, total_bytes = getter(device)
    except Exception as exc:
        return {
            "status": "unavailable_in_current_context",
            "free_bytes": None,
            "total_bytes": None,
            "message": f"{type(exc).__name__}: {exc}",
        }
    return {
        "status": "ok",
        "free_bytes": int(free_bytes),
        "total_bytes": int(total_bytes),
    }


def probe_cuda(
    torch_module: Any | None,
    device: str,
    load_error: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Allocate CUDA tensors and execute a synchronized matrix multiplication."""

    if torch_module is None:
        reason = (load_error or {}).get("kind", "torch_unavailable")
        message = (load_error or {}).get(
            "message", "PyTorch is unavailable in the current Python environment."
        )
        return _context_unavailable(reason, message, requested_device=device)

    try:
        cuda_available = bool(torch_module.cuda.is_available())
    except Exception as exc:
        return _context_unavailable(
            "cuda_availability_check_failed",
            f"PyTorch could not query CUDA in this process: {type(exc).__name__}: {exc}",
            requested_device=device,
        )
    if not cuda_available:
        return _context_unavailable(
            "cuda_not_available_in_current_process",
            "PyTorch cannot access CUDA from the current process.",
            requested_device=device,
        )

    try:
        properties = torch_module.cuda.get_device_properties(device)
        memory_info_before = _cuda_memory_info(torch_module, device)
        torch_module.cuda.reset_peak_memory_stats(device)

        matrix_size = 64
        left = torch_module.arange(
            matrix_size * matrix_size,
            dtype=torch_module.float32,
            device=device,
        ).reshape(matrix_size, matrix_size)
        left = left / float(matrix_size * matrix_size)
        right = left.transpose(0, 1).contiguous()
        product = torch_module.matmul(left, right)
        torch_module.cuda.synchronize(device)
        memory_info_after = _cuda_memory_info(torch_module, device)

        checksum = float(product.sum().item())
        allocated_bytes = int(torch_module.cuda.memory_allocated(device))
        peak_allocated_bytes = int(torch_module.cuda.max_memory_allocated(device))
    except Exception as exc:
        return _context_unavailable(
            "cuda_tensor_operation_failed_in_current_context",
            f"The real CUDA tensor operation failed: {type(exc).__name__}: {exc}",
            requested_device=device,
            exception_type=type(exc).__name__,
        )

    return {
        "status": "passed",
        "reason": None,
        "host_gpu_assessment": "verified_from_current_context",
        "requested_device": device,
        "operation": "64x64 CUDA matrix multiplication plus device synchronization",
        "result_checksum": checksum,
        "allocated_bytes": allocated_bytes,
        "peak_allocated_bytes": peak_allocated_bytes,
        "memory_info_before": memory_info_before,
        "memory_info_after": memory_info_after,
        "device": {
            "name": str(properties.name),
            "compute_capability": [int(properties.major), int(properties.minor)],
            "total_memory_bytes": int(properties.total_memory),
        },
    }


def collect_environment(device: str = "cuda:0", disk_path: Path | None = None) -> dict[str, Any]:
    """Collect the complete environment report."""

    torch_module, load_error = _load_torch()
    return {
        "schema_version": REPORT_SCHEMA_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": _python_report(),
        "os": _os_report(),
        "packages": _package_report(),
        "resources": {
            "ram": _ram_report(),
            "disk": _disk_report(disk_path or Path.cwd()),
        },
        "nvidia_smi": _nvidia_smi_report(),
        "nvcc": _nvcc_report(),
        "pytorch": _pytorch_report(torch_module, load_error),
        "cuda_probe": probe_cuda(torch_module, device, load_error),
    }


def _cuda_device(value: str) -> str:
    prefix, separator, index = value.partition(":")
    if prefix != "cuda" or not separator or not index.isdigit():
        raise argparse.ArgumentTypeError("--device must use the form cuda:<non-negative-index>")
    return value


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Report Phase 0 environment details and run a real CUDA tensor probe."
    )
    parser.add_argument(
        "--require-cuda",
        action="store_true",
        help="Exit nonzero unless the real CUDA tensor operation passes.",
    )
    parser.add_argument(
        "--device",
        default="cuda:0",
        type=_cuda_device,
        help="CUDA device for the tensor probe (default: cuda:0).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional path at which to write the same JSON report printed to stdout.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    report = collect_environment(device=args.device)
    cuda_verified = report["cuda_probe"]["status"] == "passed"
    report["invocation"] = {
        "require_cuda": bool(args.require_cuda),
        "requested_device": args.device,
    }
    report["phase0_cuda_gate"] = {
        "status": "passed" if cuda_verified else "context_unavailable",
        "requirement_met": cuda_verified,
    }

    serialized = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized, encoding="utf-8")
    sys.stdout.write(serialized)

    if args.require_cuda and not cuda_verified:
        return EXIT_CUDA_REQUIRED_BUT_UNVERIFIED
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
