from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import verify_environment  # noqa: E402


class _FakeTensor:
    def __init__(self, calls: list[object]) -> None:
        self.calls = calls

    def reshape(self, rows: int, columns: int) -> "_FakeTensor":
        self.calls.append(("reshape", rows, columns))
        return self

    def __truediv__(self, denominator: float) -> "_FakeTensor":
        self.calls.append(("divide", denominator))
        return self

    def transpose(self, dimension_0: int, dimension_1: int) -> "_FakeTensor":
        self.calls.append(("transpose", dimension_0, dimension_1))
        return self

    def contiguous(self) -> "_FakeTensor":
        self.calls.append("contiguous")
        return self

    def sum(self) -> "_FakeTensor":
        self.calls.append("sum")
        return self

    def item(self) -> float:
        self.calls.append("item")
        return 42.5


class _FakeCuda:
    def __init__(self, calls: list[object], available: bool = True) -> None:
        self.calls = calls
        self.available = available
        self.memory_info_call_count = 0

    def is_available(self) -> bool:
        self.calls.append("is_available")
        return self.available

    def device_count(self) -> int:
        return 1 if self.available else 0

    def get_device_properties(self, device: str) -> SimpleNamespace:
        self.calls.append(("get_device_properties", device))
        return SimpleNamespace(
            name="Test GPU",
            major=12,
            minor=0,
            total_memory=16 * 1024**3,
        )

    def reset_peak_memory_stats(self, device: str) -> None:
        self.calls.append(("reset_peak_memory_stats", device))

    def synchronize(self, device: str) -> None:
        self.calls.append(("synchronize", device))

    def memory_allocated(self, device: str) -> int:
        self.calls.append(("memory_allocated", device))
        return 49152

    def max_memory_allocated(self, device: str) -> int:
        self.calls.append(("max_memory_allocated", device))
        return 65536

    def mem_get_info(self, device: str) -> tuple[int, int]:
        self.memory_info_call_count += 1
        self.calls.append(("mem_get_info", device))
        total = 16 * 1024**3
        free = 15 * 1024**3 - (self.memory_info_call_count - 1) * 1024
        return free, total


class _FakeTorch:
    __version__ = "2.test"
    float32 = "float32"
    version = SimpleNamespace(cuda="13.test")
    backends = SimpleNamespace(cudnn=SimpleNamespace(version=lambda: 9999))

    def __init__(self, available: bool = True) -> None:
        self.calls: list[object] = []
        self.cuda = _FakeCuda(self.calls, available=available)

    def arange(self, count: int, *, dtype: object, device: str) -> _FakeTensor:
        self.calls.append(("arange", count, dtype, device))
        return _FakeTensor(self.calls)

    def matmul(self, left: _FakeTensor, right: _FakeTensor) -> _FakeTensor:
        self.calls.append("matmul")
        return _FakeTensor(self.calls)


def _minimal_report(cuda_status: str) -> dict[str, object]:
    return {
        "schema_version": 1,
        "cuda_probe": {
            "status": cuda_status,
            "host_gpu_assessment": (
                "verified_from_current_context"
                if cuda_status == "passed"
                else "not_determined"
            ),
        },
    }


class CudaProbeTests(unittest.TestCase):
    def test_missing_torch_is_context_unavailable_not_host_absent(self) -> None:
        result = verify_environment.probe_cuda(
            None,
            "cuda:0",
            {"kind": "not_installed", "message": "PyTorch is not installed."},
        )

        self.assertEqual(result["status"], "context_unavailable")
        self.assertEqual(result["reason"], "not_installed")
        self.assertEqual(result["host_gpu_assessment"], "not_determined")
        self.assertIn("does not establish", result["scope_note"])

    def test_cuda_unavailable_is_scoped_to_current_process(self) -> None:
        fake_torch = _FakeTorch(available=False)

        result = verify_environment.probe_cuda(fake_torch, "cuda:0")

        self.assertEqual(result["status"], "context_unavailable")
        self.assertEqual(result["reason"], "cuda_not_available_in_current_process")
        self.assertEqual(result["host_gpu_assessment"], "not_determined")

    def test_available_cuda_runs_allocation_matmul_and_synchronization(self) -> None:
        fake_torch = _FakeTorch(available=True)

        result = verify_environment.probe_cuda(fake_torch, "cuda:0")

        self.assertEqual(result["status"], "passed")
        self.assertEqual(result["device"]["compute_capability"], [12, 0])
        self.assertEqual(result["result_checksum"], 42.5)
        self.assertIn(("arange", 4096, "float32", "cuda:0"), fake_torch.calls)
        self.assertIn("matmul", fake_torch.calls)
        self.assertIn(("synchronize", "cuda:0"), fake_torch.calls)
        self.assertEqual(result["memory_info_before"]["status"], "ok")
        self.assertEqual(result["memory_info_before"]["free_bytes"], 15 * 1024**3)
        self.assertEqual(result["memory_info_after"]["free_bytes"], 15 * 1024**3 - 1024)
        self.assertEqual(fake_torch.calls.count(("mem_get_info", "cuda:0")), 2)

    def test_available_cuda_passes_when_memory_info_api_is_unsupported(self) -> None:
        fake_torch = _FakeTorch(available=True)
        fake_torch.cuda.mem_get_info = None  # type: ignore[method-assign]

        result = verify_environment.probe_cuda(fake_torch, "cuda:0")

        self.assertEqual(result["status"], "passed")
        self.assertEqual(result["memory_info_before"]["status"], "unsupported")
        self.assertEqual(result["memory_info_after"]["status"], "unsupported")


class CommandReportTests(unittest.TestCase):
    @mock.patch("scripts.verify_environment.subprocess.run")
    def test_nvidia_smi_reports_total_and_free_vram(self, run: mock.Mock) -> None:
        run.return_value = SimpleNamespace(
            returncode=0,
            stdout="Test GPU, 595.71.05, 16303, 15001\n",
            stderr="",
        )

        result = verify_environment._nvidia_smi_report()

        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["gpus"][0]["memory_total_mib"], 16303)
        self.assertEqual(result["gpus"][0]["memory_free_mib"], 15001)
        command = run.call_args.args[0]
        self.assertIn("memory.total,memory.free", command[1])

    @mock.patch("scripts.verify_environment.subprocess.run")
    def test_command_not_found_is_reported_without_raising(self, run: mock.Mock) -> None:
        run.side_effect = FileNotFoundError

        result = verify_environment._command_report(("missing-command", "--version"))

        self.assertEqual(result["status"], "command_not_found")
        self.assertIsNone(result["returncode"])


class MainTests(unittest.TestCase):
    @mock.patch("scripts.verify_environment.collect_environment")
    def test_require_cuda_exits_nonzero_and_emits_json_when_unavailable(
        self, collect_environment: mock.Mock
    ) -> None:
        collect_environment.return_value = _minimal_report("context_unavailable")
        stdout = io.StringIO()

        with mock.patch("sys.stdout", stdout):
            exit_code = verify_environment.main(["--require-cuda", "--device", "cuda:0"])

        payload = json.loads(stdout.getvalue())
        self.assertEqual(exit_code, verify_environment.EXIT_CUDA_REQUIRED_BUT_UNVERIFIED)
        self.assertEqual(payload["phase0_cuda_gate"]["status"], "context_unavailable")
        self.assertFalse(payload["phase0_cuda_gate"]["requirement_met"])
        self.assertEqual(payload["cuda_probe"]["host_gpu_assessment"], "not_determined")

    @mock.patch("scripts.verify_environment.collect_environment")
    def test_successful_probe_passes_required_gate_and_writes_output(
        self, collect_environment: mock.Mock
    ) -> None:
        collect_environment.return_value = _minimal_report("passed")
        stdout = io.StringIO()

        with tempfile.TemporaryDirectory() as temporary_directory:
            output = Path(temporary_directory) / "nested" / "environment.json"
            with mock.patch("sys.stdout", stdout):
                exit_code = verify_environment.main(
                    ["--require-cuda", "--device", "cuda:0", "--output", str(output)]
                )

            self.assertEqual(exit_code, verify_environment.EXIT_OK)
            self.assertTrue(output.is_file())
            self.assertEqual(json.loads(output.read_text(encoding="utf-8")), json.loads(stdout.getvalue()))

    @mock.patch("scripts.verify_environment.collect_environment")
    def test_unavailable_cuda_is_informational_without_required_gate(
        self, collect_environment: mock.Mock
    ) -> None:
        collect_environment.return_value = _minimal_report("context_unavailable")

        with mock.patch("sys.stdout", io.StringIO()):
            exit_code = verify_environment.main(["--device", "cuda:0"])

        self.assertEqual(exit_code, verify_environment.EXIT_OK)

    def test_device_parser_rejects_non_cuda_device(self) -> None:
        with self.assertRaises(SystemExit):
            verify_environment._build_parser().parse_args(["--device", "cpu"])


if __name__ == "__main__":
    unittest.main()
