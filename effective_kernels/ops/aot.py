import subprocess
from pathlib import Path
from typing import Type

import torch

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32
from cutlass.cute.runtime import (
    make_fake_compact_tensor,
    make_fake_tensor,
    make_fake_stream,
)

from effective_kernels.ops.utils import torch_dtype_to_cutlass


class AOTModuleWrapper:
    def __init__(self, aot_mod, function_name):
        self.aot_mod = aot_mod
        self.function_name = function_name
        self._func = getattr(aot_mod, function_name)

    def __call__(self, *args, **kwargs):
        return self._func(*args, **kwargs)


def _dtype_str(dtype: torch.dtype) -> str:
    if dtype == torch.bfloat16:
        return "bf16"
    elif dtype == torch.float16:
        return "fp16"
    else:
        raise ValueError(f"Unsupported dtype: {dtype}")


def _get_aot_dir() -> Path:
    pkg_dir = Path(__file__).resolve().parent.parent
    return pkg_dir / "aot_kernels"


def find_aot_so(
    dtype: torch.dtype,
    qhead_per_kvhead: int,
    num_kv_heads: int,
    head_dim: int,
    topk: int,
    aot_dir: Path = None,
) -> Path | None:
    if aot_dir is None:
        aot_dir = _get_aot_dir()
    filename = _compile_key_to_filename(dtype, qhead_per_kvhead, num_kv_heads, head_dim, topk)
    so_path = aot_dir / filename
    if so_path.exists():
        return so_path
    return None


def load_aot_module(lib_path: str | Path):
    return cute.runtime.load_module(str(lib_path), enable_tvm_ffi=True)


def load_or_jit(compile_key, aot_so_path, function_name, jit_fn):
    if aot_so_path is not None:
        import logging
        logging.getLogger(__name__).info(f"Loading AOT kernel from {aot_so_path}")
        aot_mod = load_aot_module(aot_so_path)
        return AOTModuleWrapper(aot_mod, function_name)
    else:
        import logging
        logging.getLogger(__name__).info(f"AOT kernel not found, falling back to JIT for {compile_key}")
        return jit_fn()


def _compile_key_to_filename(
    dtype: torch.dtype,
    qhead_per_kvhead: int,
    num_kv_heads: int,
    head_dim: int,
    topk: int,
) -> str:
    return f"sparse_attn_{_dtype_str(dtype)}_h{head_dim}_qh{qhead_per_kvhead}_kv{num_kv_heads}_topk{topk}.so"


AOT_CONFIGS = [
    {"qhead_per_kvhead": 8, "num_kv_heads": 4, "head_dim": 128, "topk": 2048},
    {"qhead_per_kvhead": 8, "num_kv_heads": 2, "head_dim": 128, "topk": 2048},
    {"qhead_per_kvhead": 8, "num_kv_heads": 1, "head_dim": 128, "topk": 2048},
    {"qhead_per_kvhead": 2, "num_kv_heads": 8, "head_dim": 128, "topk": 128},
]


def _make_fake_tensors_for_sparse_attn(
    dtype: Type[cutlass.Numeric],
    qhead_per_kvhead: int,
    head_dim: int,
):

    softmax_scale = Float32(1.0 / (head_dim ** 0.5))

    total_q = cute.sym_int32()
    total_k = cute.sym_int32()
    batch_size_plus1 = cute.sym_int32()

    num_kv_heads = cute.sym_int32()
    num_heads_q = num_kv_heads * qhead_per_kvhead
    head_dim = cute.sym_int32(divisibility=128)

    q = make_fake_compact_tensor(
        dtype, (total_q, num_heads_q, head_dim), stride_order=(2, 1, 0), assumed_align=16
    )

    k = make_fake_compact_tensor(
        dtype, (total_k, num_kv_heads, head_dim), stride_order=(2, 1, 0), assumed_align=16
    )

    v = make_fake_compact_tensor(
        dtype, (total_k, num_kv_heads, head_dim), stride_order=(2, 1, 0), assumed_align=16
    )

    o = make_fake_compact_tensor(
        dtype, (total_q, num_heads_q, head_dim), stride_order=(2, 1, 0), assumed_align=16
    )

    lse = make_fake_compact_tensor(
        Float32, (num_heads_q, total_q), stride_order=(1, 0), assumed_align=4
    )

    cu_seqlens_q = make_fake_compact_tensor(
        Int32, (batch_size_plus1,), stride_order=(0,), assumed_align=4
    )

    indices_last_dim = cute.sym_int32(divisibility=256)
    indices = make_fake_compact_tensor(
        Int32, (total_q, indices_last_dim), stride_order=(1, 0), assumed_align=16
    )

    mask_last_dim = cute.sym_int32(divisibility=256)
    q_mask = make_fake_compact_tensor(
        Int32, (total_q, mask_last_dim), stride_order=(1, 0), assumed_align=16
    )

    unique_counts = make_fake_compact_tensor(
        Int32, (total_q,), stride_order=(0,), assumed_align=4
    )

    stream = make_fake_stream(use_tvm_ffi_env_stream=True)

    return (
        q, k, v, o, lse, cu_seqlens_q,
        indices, unique_counts, q_mask, softmax_scale, stream,
    )


def export_sparse_attn_aot(
    dtype: torch.dtype = torch.bfloat16,
    qhead_per_kvhead: int = 8,
    num_kv_heads: int = 4,
    head_dim: int = 128,
    topk: int = 2048,
    output_dir: str | Path = None,
    function_name: str = None,
) -> Path:
    if output_dir is None:
        output_dir = _get_aot_dir()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if function_name is None:
        function_name = f"sparse_attn_{_dtype_str(dtype)}_h{head_dim}_qh{qhead_per_kvhead}_kv{num_kv_heads}_topk{topk}"

    filename = _compile_key_to_filename(dtype, qhead_per_kvhead, num_kv_heads, head_dim, topk)
    obj_path = output_dir / f"{function_name}.o"
    so_path = output_dir / filename

    from effective_kernels.kernel.attention.sparse_fwd import SparseAttnFwd

    cutlass_dtype = torch_dtype_to_cutlass(dtype)
    kernel = SparseAttnFwd(
        dtype=cutlass_dtype,
        qhead_per_kvhead=qhead_per_kvhead,
        topk=topk,
        num_kv_heads=num_kv_heads,
        hdim=head_dim,
    )

    fake_tensors = _make_fake_tensors_for_sparse_attn(
        cutlass_dtype, qhead_per_kvhead, head_dim,
    )

    compiled = cute.compile(
        kernel,
        *fake_tensors,
        options="--enable-tvm-ffi",
    )

    compiled.export_to_c(str(obj_path), function_name=function_name)

    shared_libs = cute.runtime.find_runtime_libraries(enable_tvm_ffi=True)
    cmd = ["gcc", "-shared", "-o", str(so_path), str(obj_path), *shared_libs]
    subprocess.run(cmd, check=True)

    return so_path


def export_all_aot_kernels(output_dir: str | Path = None, dtype: torch.dtype = torch.bfloat16):
    so_paths = []
    for config in AOT_CONFIGS:
        so_path = export_sparse_attn_aot(
            dtype=dtype,
            qhead_per_kvhead=config["qhead_per_kvhead"],
            num_kv_heads=config["num_kv_heads"],
            head_dim=config["head_dim"],
            topk=config["topk"],
            output_dir=output_dir,
        )
        so_paths.append(so_path)
    return so_paths


__all__ = [
    "AOTModuleWrapper",
    "export_sparse_attn_aot",
    "export_all_aot_kernels",
    "find_aot_so",
    "load_aot_module",
    "load_or_jit",
    "AOT_CONFIGS",
]
