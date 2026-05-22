"""
Sparse Attention Forward Operation

High-performance sparse attention implementation using CuTe DSL.
Supports TVM FFI and AOT compilation.
"""

from typing import Optional, Tuple, Union

import torch

import cutlass
import cutlass.cute as cute
from cutlass import Float32
from cutlass.cute.runtime import from_dlpack

from effective_kernels.ops.utils import torch_dtype_to_cutlass
from effective_kernels.ops.aot import find_aot_so, load_or_jit, _dtype_str

def sparse_attention_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    indices: torch.Tensor,
    q_mask: torch.Tensor,
    unique_counts: torch.Tensor,
    topk: int = 2048,
    return_lse: bool = False,
    scale: Optional[float] = None,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:

    total_q, num_heads_q, head_dim = q.shape
    total_k, num_heads_k, _ = k.shape
    qhead_per_kvhead = num_heads_q // num_heads_k

    output = torch.empty_like(q)

    lse = torch.empty(
        (num_heads_q, total_q),
        dtype=torch.float32,
        device=q.device
    )

    if scale is None:
        softmax_scale = 1.0 / (head_dim ** 0.5)
    else:
        softmax_scale = scale

    compile_key = (
        q.dtype,
        qhead_per_kvhead,
        num_heads_k,
        head_dim,
        topk,
    )

    if compile_key not in sparse_attention_forward.compile_cache:
        aot_so_path = find_aot_so(q.dtype, qhead_per_kvhead, num_heads_k, head_dim, topk)
        function_name = f"sparse_attn_{_dtype_str(q.dtype)}_h{head_dim}_qh{qhead_per_kvhead}_kv{num_heads_k}_topk{topk}"

        def _jit_compile():
            from effective_kernels.kernel.attention.sparse_fwd import SparseAttnFwd

            q_cute_tensor = from_dlpack(q.detach(), assumed_align=16, enable_tvm_ffi=True).mark_layout_dynamic(leading_dim=2)
            k_cute_tensor = from_dlpack(k.detach(), assumed_align=16, enable_tvm_ffi=True).mark_layout_dynamic(leading_dim=2)
            v_cute_tensor = from_dlpack(v.detach(), assumed_align=16, enable_tvm_ffi=True).mark_layout_dynamic(leading_dim=2)
            o_cute_tensor = from_dlpack(output.detach(), assumed_align=16, enable_tvm_ffi=True).mark_layout_dynamic(leading_dim=2)
            lse_cute_tensor = from_dlpack(lse.detach(), assumed_align=4, enable_tvm_ffi=True).mark_layout_dynamic(leading_dim=1)
            q_seqlens_cute_tensor = from_dlpack(cu_seqlens_q.detach(), assumed_align=4, enable_tvm_ffi=True).mark_layout_dynamic(leading_dim=0)
            indices_cute_tensor = from_dlpack(indices.detach(), assumed_align=16, enable_tvm_ffi=True).mark_layout_dynamic(leading_dim=1)
            q_mask_cute_tensor = from_dlpack(q_mask.detach(), assumed_align=16, enable_tvm_ffi=True).mark_layout_dynamic(leading_dim=1)
            unique_counts_cute_tensor = from_dlpack(unique_counts.detach(), assumed_align=4, enable_tvm_ffi=True).mark_layout_dynamic(leading_dim=0)
            cutlass_dtype = torch_dtype_to_cutlass(q.dtype)
            kernel = SparseAttnFwd(
                dtype=cutlass_dtype,
                qhead_per_kvhead=qhead_per_kvhead,
                topk=topk,
                num_kv_heads=num_heads_k,
                hdim=head_dim,
            )
            current_stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
            return cute.compile(
                kernel,
                q_cute_tensor,
                k_cute_tensor,
                v_cute_tensor,
                o_cute_tensor,
                lse_cute_tensor,
                q_seqlens_cute_tensor,
                indices_cute_tensor,
                unique_counts_cute_tensor,
                q_mask_cute_tensor,
                cutlass.Float32(softmax_scale),
                current_stream,
                options="--enable-tvm-ffi",
            )

        sparse_attention_forward.compile_cache[compile_key] = load_or_jit(
            compile_key, aot_so_path, function_name, _jit_compile,
        )

    sparse_attention_forward.compile_cache[compile_key](
        q,
        k,
        v,
        output,
        lse,
        cu_seqlens_q,
        indices,
        unique_counts,
        q_mask,
        softmax_scale,
    )

    if return_lse:
        return output, lse
    else:
        return output

sparse_attention_forward.compile_cache = {}
