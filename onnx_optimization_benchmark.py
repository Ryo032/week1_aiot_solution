from __future__ import annotations

import inspect
import json
import time
from pathlib import Path
from typing import Any

import numpy as np


def affine_quantize_dequantize(
    values: np.ndarray[Any, Any],
    q_min: int = -128,
    q_max: int = 127,
) -> dict[str, Any]:
    """Minh họa toán học lượng tử hóa Affine FP32 -> INT8 -> FP32 và đo sai số."""
    arr = np.asarray(values, dtype=np.float32)
    r_min = float(np.min(arr))
    r_max = float(np.max(arr))
    if r_max == r_min:
        zeros = np.zeros_like(arr, dtype=np.int8)
        return {
            "scale": 1.0,
            "zero_point": 0,
            "quantized": zeros.tolist(),
            "dequantized": arr.tolist(),
            "max_abs_error": 0.0,
        }

    scale = (r_max - r_min) / (q_max - q_min)
    zero_point = int(np.clip(round(q_min - r_min / scale), q_min, q_max))

    q_vals = np.clip(np.round(arr / scale) + zero_point, q_min, q_max).astype(np.int8)
    r_hat = scale * (q_vals.astype(np.float32) - zero_point)
    max_abs_error = float(np.max(np.abs(arr - r_hat)))
    return {
        "scale": round(scale, 6),
        "zero_point": zero_point,
        "quantized": q_vals.tolist(),
        "dequantized": np.round(r_hat, 4).tolist(),
        "max_abs_error": round(max_abs_error, 6),
    }


def compute_structured_pruning_stats(
    c_in: int = 3,
    c1_out: int = 64,
    c2_out: int = 128,
    kernel_size: int = 3,
    img_size: int = 224,
    prune_ratio: float = 0.5,
) -> dict[str, float]:
    """Tính toán định lượng mức giảm tham số, dung lượng và MACs sau Structured Pruning + INT8."""
    if not 0.0 <= prune_ratio < 1.0:
        raise ValueError("prune_ratio phai nam trong khoang [0.0, 1.0).")

    keep_ratio = 1.0 - prune_ratio
    c1_pruned = max(1, int(round(c1_out * keep_ratio)))
    c2_pruned = max(1, int(round(c2_out * keep_ratio)))

    k_sq = kernel_size * kernel_size
    pixels = img_size * img_size

    params_orig = (c1_out * c_in * k_sq) + (c2_out * c1_out * k_sq)
    params_pruned = (c1_pruned * c_in * k_sq) + (c2_pruned * c1_pruned * k_sq)

    size_fp32_kb = (params_orig * 4) / 1024.0
    size_pruned_int8_kb = (params_pruned * 1) / 1024.0

    macs_orig_g = (pixels * params_orig) / 1e9
    macs_pruned_g = (pixels * params_pruned) / 1e9

    return {
        "params_orig": float(params_orig),
        "params_pruned": float(params_pruned),
        "size_fp32_kb": round(size_fp32_kb, 2),
        "size_pruned_int8_kb": round(size_pruned_int8_kb, 2),
        "compression_ratio": round(size_fp32_kb / size_pruned_int8_kb, 2),
        "macs_orig_g": round(macs_orig_g, 2),
        "macs_pruned_g": round(macs_pruned_g, 2),
    }


def run_onnx_optimization_benchmark(
    output_dir: str | Path = "artifacts_week7_onnx",
    in_features: int = 16,
    hidden_dim: int = 256,
    warmup: int = 15,
    runs: int = 100,
) -> dict[str, Any]:
    """Xuất mô hình PyTorch -> ONNX FP32 -> ONNX INT8 và benchmark tốc độ theo Batch Size."""
    import onnxruntime as ort  # type: ignore[import-untyped]
    import torch
    import torch.nn as nn
    from onnxruntime.quantization import (  # type: ignore[import-untyped]
        QuantType,
        quantize_dynamic,
    )

    class AIoTFailureMLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(in_features, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 2),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out: torch.Tensor = self.net(x)
            return out

    torch.manual_seed(42)
    rng = np.random.default_rng(42)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = out_dir / "aiot_mlp_fp32.onnx"
    int8_path = out_dir / "aiot_mlp_int8.onnx"

    # 1. Khởi tạo & xuất PyTorch sang ONNX với trục batch động (dynamic_axes)
    model = AIoTFailureMLP()
    model.eval()
    dummy_input = torch.randn(1, in_features, dtype=torch.float32)

    export_kwargs: dict[str, Any] = {
        "export_params": True,
        "opset_version": 17,
        "do_constant_folding": True,
        "input_names": ["input"],
        "output_names": ["logits"],
        "dynamic_axes": {"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    torch.onnx.export(model, (dummy_input,), str(fp32_path), **export_kwargs)

    # 2. Lượng tử hóa Động sang INT8 (dùng QUInt8 tương thích tối ưu mọi CPU x86/ARM)
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QUInt8,
    )

    # 3. Hàm đo tốc độ chuẩn hóa (Warm-up + p50/p95 + Throughput)
    def _bench_pytorch(x_np: np.ndarray[Any, Any]) -> tuple[np.ndarray[Any, Any], dict[str, float]]:
        model.eval()
        x_tensor = torch.from_numpy(x_np)
        lat_ms: list[float] = []
        with torch.no_grad():
            for _ in range(warmup):
                _ = model(x_tensor)
            out = model(x_tensor)
            for _ in range(runs):
                t0 = time.perf_counter()
                out = model(x_tensor)
                lat_ms.append((time.perf_counter() - t0) * 1000.0)
        p50 = float(np.percentile(lat_ms, 50))
        p95 = float(np.percentile(lat_ms, 95))
        return out.numpy(), {
            "p50_ms": round(p50, 4),
            "p95_ms": round(p95, 4),
            "throughput_samples_per_sec": round(x_np.shape[0] * 1000.0 / p50, 1),
        }

    def _bench_ort(
        model_path: Path, x_np: np.ndarray[Any, Any]
    ) -> tuple[np.ndarray[Any, Any], dict[str, float]]:
        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_opts.intra_op_num_threads = 1
        session = ort.InferenceSession(
            str(model_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        input_name = session.get_inputs()[0].name
        lat_ms: list[float] = []
        for _ in range(warmup):
            _ = session.run(None, {input_name: x_np})
        out = session.run(None, {input_name: x_np})[0]
        for _ in range(runs):
            t0 = time.perf_counter()
            out = session.run(None, {input_name: x_np})[0]
            lat_ms.append((time.perf_counter() - t0) * 1000.0)
        p50 = float(np.percentile(lat_ms, 50))
        p95 = float(np.percentile(lat_ms, 95))
        return np.asarray(out), {
            "p50_ms": round(p50, 4),
            "p95_ms": round(p95, 4),
            "throughput_samples_per_sec": round(x_np.shape[0] * 1000.0 / p50, 1),
        }

    # 4. Chạy đối chiếu cả Batch = 1 và Batch = 32
    benchmarks: dict[str, Any] = {}
    for batch_size in (1, 32):
        x_sample = rng.standard_normal((batch_size, in_features)).astype(np.float32)
        pt_out, pt_stats = _bench_pytorch(x_sample)
        ort_fp32_out, ort_fp32_stats = _bench_ort(fp32_path, x_sample)
        ort_int8_out, ort_int8_stats = _bench_ort(int8_path, x_sample)

        fp32_max_diff = float(np.max(np.abs(pt_out - ort_fp32_out)))
        int8_max_diff = float(np.max(np.abs(pt_out - ort_int8_out)))
        speedup_ort_fp32 = pt_stats["p50_ms"] / max(ort_fp32_stats["p50_ms"], 1e-6)
        speedup_ort_int8 = pt_stats["p50_ms"] / max(ort_int8_stats["p50_ms"], 1e-6)

        benchmarks[f"batch_{batch_size}"] = {
            "pytorch_fp32": pt_stats,
            "onnx_fp32": ort_fp32_stats,
            "onnx_int8": ort_int8_stats,
            "fp32_max_abs_diff": round(fp32_max_diff, 6),
            "int8_max_abs_diff": round(int8_max_diff, 6),
            "speedup_onnx_fp32_vs_pytorch": round(speedup_ort_fp32, 2),
            "speedup_onnx_int8_vs_pytorch": round(speedup_ort_int8, 2),
        }

    fp32_kb = round(fp32_path.stat().st_size / 1024.0, 2)
    int8_kb = round(int8_path.stat().st_size / 1024.0, 2)

    report: dict[str, Any] = {
        "model_sizes_kb": {
            "onnx_fp32_kb": fp32_kb,
            "onnx_int8_kb": int8_kb,
            "size_reduction_ratio": round(fp32_kb / max(int8_kb, 1e-6), 2),
        },
        "benchmarks": benchmarks,
    }
    (out_dir / "onnx_benchmark_week7.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    quant_demo = affine_quantize_dequantize(np.array([0.00, 0.42, 1.18, 2.35, 3.00], dtype=np.float32))
    pruning_demo = compute_structured_pruning_stats()
    onnx_report = run_onnx_optimization_benchmark()

    full_output = {
        "affine_quantization_walkthrough": quant_demo,
        "structured_pruning_walkthrough": pruning_demo,
        "onnx_runtime_benchmark": onnx_report,
    }
    print(json.dumps(full_output, indent=2, ensure_ascii=False))
