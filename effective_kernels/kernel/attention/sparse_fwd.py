from types import SimpleNamespace
from typing import Type, Callable, Optional
from functools import partial
import math

import cuda.bindings.driver as cuda

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
from cutlass import Float32, Int32, Int64, const_expr
from cutlass.cute.nvgpu import cpasync, warpgroup
from cutlass.utils import LayoutEnum
import cutlass.utils.hopper_helpers as hopper_helpers
from cutlass.pipeline import PipelineAsync, MbarrierArray, PipelineProducer, PipelineConsumer
from cutlass.pipeline.sm90 import ImmutableResourceHandle

from effective_kernels.kernel import cute_utils
from effective_kernels.kernel.attention import (
    SparseAttnScheduler,
    SparseAttnTileSchedulerArguments,
    NamedBarrierFwd,
    Softmax,
)

class SparseAttnFwd:

    def __init__(
        self,
        dtype: Type[cutlass.Numeric],
        qhead_per_kvhead: int = 1,
        topk: int = 2048,
        num_kv_heads: int = 4,
        hdim: int = 128,
    ):
        self.dtype = dtype
        self.qhead_per_kvhead = qhead_per_kvhead
        self.tile_m = 128
        self.tile_n = 128
        self.q_stages = 1
        self.k_stages = 2
        self.v_stages = 2
        self.buffer_align_bytes = 1024
        self.unique_pack_factor = self.tile_m // self.qhead_per_kvhead
        self.topk = topk
        self.num_kv_heads = num_kv_heads
        self.hdim = hdim

    def _get_smem_layout_atom(self):
        sQ_layout_atom = warpgroup.make_smem_layout_atom(
            hopper_helpers.get_smem_layout_atom(LayoutEnum.ROW_MAJOR, self.dtype, self.hdim),
            self.dtype,
        )
        sK_layout_atom = sQ_layout_atom
        sV_layout_atom = warpgroup.make_smem_layout_atom(
            hopper_helpers.get_smem_layout_atom(
                LayoutEnum.ROW_MAJOR, self.dtype, self.hdim
            ),
            self.dtype,
        )
        sO_layout_atom = sV_layout_atom
        return sQ_layout_atom, sK_layout_atom, sV_layout_atom, sO_layout_atom

    def _get_tiled_mma(self):
        tiled_mma_qk = hopper_helpers.make_trivial_tiled_mma(
            self.dtype,
            self.dtype,
            warpgroup.OperandMajorMode.K,
            warpgroup.OperandMajorMode.K,
            Float32,
            atom_layout_mnk=(self.tile_m // 64, 1, 1),
            tiler_mn=(64, self.tile_n),
        )
        tiled_mma_pv = hopper_helpers.make_trivial_tiled_mma(
            self.dtype,
            self.dtype,
            warpgroup.OperandMajorMode.K,
            warpgroup.OperandMajorMode.MN,
            Float32,
            atom_layout_mnk=(self.tile_m // 64, 1, 1),
            tiler_mn=(64, self.hdim),
            a_source=warpgroup.OperandSource.RMEM,
        )
        return tiled_mma_qk, tiled_mma_pv
    
    def _get_shared_storage_cls(self):
        sQ_struct, sK_struct, sV_struct = [
            cute.struct.Align[
                cute.struct.MemRange[self.dtype, cute.cosize(layout)], self.buffer_align_bytes
            ]
            for layout in (self.sQ_layout, self.sK_layout, self.sV_layout)
        ]
        mbar_ptr_Q_struct = cute.struct.MemRange[cutlass.Int64, self.q_stages * 2]
        mbar_ptr_K_struct = cute.struct.MemRange[cutlass.Int64, self.k_stages * 2]
        mbar_ptr_V_struct = cute.struct.MemRange[cutlass.Int64, self.v_stages * 2]
        mbar_ptr_O_struct = cute.struct.MemRange[cutlass.Int64, 1]

        @cute.struct
        class SharedStorageQKV:
            mbar_ptr_Q: mbar_ptr_Q_struct
            mbar_ptr_K: mbar_ptr_K_struct
            mbar_ptr_V: mbar_ptr_V_struct
            mbar_ptr_O: mbar_ptr_O_struct
            sV: sV_struct
            sQ: sQ_struct
            sK: sK_struct

        return SharedStorageQKV

    def _check_type(
        self,
        mQ_type: Type[cutlass.Numeric],
        mK_type: Type[cutlass.Numeric],
        mV_type: Type[cutlass.Numeric],
        mO_type: Type[cutlass.Numeric],
        mLSE_type: Type[cutlass.Numeric],
        mCuSeqlensQ_type: Type[cutlass.Numeric],
        mIndices_type: Type[cutlass.Numeric],
        mQMask_type: Type[cutlass.Numeric],
    ):
        # Get the data type and check if it is fp16 or bf16
        if const_expr(not (mQ_type == mK_type == mV_type == mO_type)):
            raise TypeError("All tensors must have the same data type")
        if const_expr(mQ_type not in [cutlass.Float16, cutlass.BFloat16]):
            raise TypeError("Only Float16 or BFloat16 is supported")
        if const_expr(mLSE_type not in [None, Float32]):
            raise TypeError("LSE tensor must be Float32")
        if const_expr(mCuSeqlensQ_type not in [None, Int32]):
            raise TypeError("cu_seqlens_q tensor must be Int32")
        if const_expr(mQMask_type not in [Int32]):
            raise TypeError("mask tensor must be Int32")
        if const_expr(mIndices_type not in [None, Int32]):
            raise TypeError("indices tensor must be Int32")
        assert mQ_type == self.dtype
    
    def _setup_attributes(self):
        sQ_layout_atom, sK_layout_atom, sV_layout_atom, sO_layout_atom = (
            self._get_smem_layout_atom()
        )
        self.sQ_layout = cute.tile_to_shape(
            sQ_layout_atom,
            (self.tile_m, self.hdim),
            (0, 1),
        )
        self.sK_layout = cute.tile_to_shape(
            sK_layout_atom,
            (self.tile_n, self.hdim, self.k_stages),
            (0, 1, 2),
        )
        self.sV_layout = cute.tile_to_shape(
            sV_layout_atom,
            (self.tile_n, self.hdim, self.v_stages),
            (0, 1, 2),
        )
        self.sO_layout = cute.tile_to_shape(
            sO_layout_atom,
            (self.tile_m, self.hdim),
            (0, 1),
        )

        universal_copy_bits = 128
        async_copy_elems = universal_copy_bits // self.dtype.width
        atom_async_copy = cute.make_copy_atom(
            cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL),
            self.dtype,
            num_bits_per_copy=universal_copy_bits,
        )
        atom_universal_copy = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(),
            self.dtype,
            num_bits_per_copy=universal_copy_bits,
        )
        shape_dim_1 = self.hdim // async_copy_elems
        tO_layout = cute.make_ordered_layout(
            (self.num_epilogue_threads // shape_dim_1, shape_dim_1),
            order=(1, 0),
        )

        out_val_layout = cute.make_layout((1, async_copy_elems), stride=(0, 1))

        self.gmem_tiled_copy_O = cute.make_tiled_copy_tv(atom_universal_copy, tO_layout, out_val_layout)

        self.kv_thread_per_row = shape_dim_1 // 2
        self.gmem_tiled_copy_atom_KV = atom_async_copy

        assert(self.tile_n % self.num_threads_per_warp_group == 0)
        indices_thread_layout = cute.make_layout(self.num_threads_per_warp_group)
        indices_val_layout = cute.make_layout(1)
        self.gmem_tiled_copy_indices = cute.make_tiled_copy_tv(
            cute.make_copy_atom(
                cute.nvgpu.CopyUniversalOp(),
                cutlass.Int32,
                num_bits_per_copy=cutlass.Int32.width,
            ),
            indices_thread_layout,
            indices_val_layout,
        )
        self.indices_per_thread = universal_copy_bits // cutlass.Int32.width

        mask_thread_layout = cute.make_layout(self.num_mma_threads)
        mask_val_layout = cute.make_layout(2)
        self.gmem_tiled_copy_mask = cute.make_tiled_copy_tv(
            cute.make_copy_atom(
                cute.nvgpu.CopyUniversalOp(),
                cutlass.Int32,
                num_bits_per_copy=cutlass.Int32.width,
            ),
            mask_thread_layout,
            mask_val_layout,
        )

        mask_tensor_block_layout = cute.coalesce(
            cute.make_layout(
                (2, 4, (min(self.qhead_per_kvhead, 8), 8 // self.qhead_per_kvhead), self.tile_n // 16),
                stride=(4 * (8 // self.qhead_per_kvhead), 1, (0, 4), 4 * (16 // self.qhead_per_kvhead))
            ),
            target_profile=(None, None, None, None),
        )
        self.mask_tensor_layout = cute.logical_product(
            mask_tensor_block_layout,
            self.topk * self.unique_pack_factor // self.tile_n,
        )

        self.mask_block_size = cute.cosize(self.mask_tensor_layout)

        lse_thread_layout = cute.make_layout(self.num_epilogue_threads // 4)
        lse_val_layout = cute.make_layout(2)
        self.gmem_tiled_copy_lse = cute.make_tiled_copy_tv(
            cute.make_copy_atom(
                cute.nvgpu.CopyUniversalOp(),
                Float32,
                num_bits_per_copy=Float32.width,
            ),
            lse_thread_layout,
            lse_val_layout,
        )
        self.lse_tensor_logical_layout = cute.make_layout(
            (2, 8, self.tile_m // 16),
            stride=(8, 1, 16)
        )

        self.smem_col_stride = self.tile_n * 128
        self.smem_stage_stride = self.smem_col_stride * (self.hdim // 64)

        self.bit_msk = 0x7
        self.yyy_msk = 0x1c0
        self.zzz_msk = 0x38
        self.shift = 3

    @staticmethod
    def pack_gqa_layout(T, qhead_per_kvhead, nheads_kv, head_idx):
        """Reshape a tensor to fold qhead_per_kvhead into the seqlen dimension (mode 0).

        The head dimension is at mode ``head_idx``.  Modes before it (1..head_idx-1)
        are kept as-is (e.g. headdim for Q/O tensors), and modes after it are kept
        as-is (e.g. batch).

        For Q/O tensors (head_idx=2):
        (seqlen_q, headdim, nheads, batch, ...) -> ((qhead_per_kvhead, seqlen_q), headdim, nheads_kv, batch, ...)
        For LSE tensors (head_idx=1):
        (seqlen_q, nheads, batch, ...) -> ((qhead_per_kvhead, seqlen_q), nheads_kv, batch, ...)
        """
        head_stride = T.stride[head_idx]
        shape_packed = (
            (qhead_per_kvhead, T.shape[0]),
            *[T.shape[i] for i in range(1, head_idx)],
            nheads_kv,
            *[T.shape[i] for i in range(head_idx + 1, len(T.shape))],
        )
        stride_packed = (
            (head_stride, T.stride[0]),
            *[T.stride[i] for i in range(1, head_idx)],
            head_stride * qhead_per_kvhead,
            *[T.stride[i] for i in range(head_idx + 1, len(T.shape))],
        )
        return cute.make_tensor(T.iterator, cute.make_layout(shape_packed, stride=stride_packed))
        
    @cute.jit
    def __call__(
        self,
        mQ: cute.Tensor,
        mK: cute.Tensor,
        mV: cute.Tensor,
        mO: cute.Tensor,
        mLSE: cute.Tensor,
        mCuSeqlensQ: cute.Tensor,
        mIndices: cute.Tensor,
        mUniqueCounts: cute.Tensor,
        mQMask: cute.Tensor,
        softmax_scale: cutlass.Float32,
        # Always keep stream as the last parameter (EnvStream: obtained implicitly via TVM FFI).
        stream: cuda.CUstream = None,
    ):
        self._check_type(
            *(
                t.element_type if t is not None else None
                for t in (mQ, mK, mV, mO, mLSE, mCuSeqlensQ, mIndices, mQMask)
            )
        )

        mQ, mK, mV, mO, mIndices, mQMask = [cute_utils.assume_tensor_aligned(t) for t in (mQ, mK, mV, mO, mIndices, mQMask)]
        mQ, mK, mV, mO = [cute_utils.select(t, [0, 2, 1]) for t in (mQ, mK, mV, mO)]
        mLSE = cute_utils.select(mLSE, [1, 0])

        tiled_mma_qk, tiled_mma_pv = self._get_tiled_mma()
        self.num_mma_threads = tiled_mma_qk.size
        self.num_threads_per_warp_group = 128
        self.num_mma_warp_groups = self.num_mma_threads // self.num_threads_per_warp_group
        self.num_threads = self.num_threads_per_warp_group * (self.num_mma_warp_groups + 1)
        self.num_epilogue_threads = self.num_mma_threads
        self.num_warps_per_warp_group = 4
        self.num_mma_regs = 216
        self.num_producer_regs = 72

        self._setup_attributes()

        SharedStorage = self._get_shared_storage_cls()
        nheads_kv = mK.shape[2]
        mQ = self.pack_gqa_layout(mQ, self.qhead_per_kvhead, nheads_kv, head_idx=2)
        mO = self.pack_gqa_layout(mO, self.qhead_per_kvhead, nheads_kv, head_idx=2)
        mLSE = self.pack_gqa_layout(mLSE, self.qhead_per_kvhead, nheads_kv, head_idx=1)

        gmem_tiled_copy_Q = cpasync.CopyBulkTensorTileG2SOp()
        tma_atom_Q, tma_tensor_Q = cpasync.make_tiled_tma_atom(
            gmem_tiled_copy_Q,
            mQ,
            self.sQ_layout,
            (self.tile_m, self.hdim),
        )
        self.tma_q_bytes = cute.size_in_bytes(self.dtype, self.sQ_layout)

        TileScheduler = SparseAttnScheduler
        tile_sched_args = SparseAttnTileSchedulerArguments(
            cute.ceil_div(cute.size(mQ.shape[0]), self.tile_m),
            self.num_kv_heads,
            cute.size(mCuSeqlensQ.shape[0] - 1),
            1,  # num_splits
            cute.size(mK.shape[0]),
            mQ.shape[1],
            total_q=cute.size(mQ.shape[0]),
            tile_shape_mn=(self.tile_m, self.tile_n),
            mCuSeqlensQ=mCuSeqlensQ,
            qhead_per_kvhead=self.qhead_per_kvhead,
            element_size=self.dtype.width // 8,
            is_persistent=False,
            lpt=False,
        )
        tile_sched_params = TileScheduler.to_underlying_arguments(tile_sched_args)
        grid_dim = TileScheduler.get_grid_shape(tile_sched_params)

        softmax_scale_log2 = softmax_scale * math.log2(math.e)

        self.kernel(
            tma_tensor_Q,
            mK,
            mV,
            mO,
            mLSE,
            mCuSeqlensQ,
            mIndices,
            mUniqueCounts,
            mQMask,
            tma_atom_Q,
            self.sQ_layout,
            self.sK_layout,
            self.sV_layout,
            self.sO_layout,
            self.mask_tensor_layout,
            self.lse_tensor_logical_layout,
            self.gmem_tiled_copy_atom_KV,
            self.gmem_tiled_copy_O,
            self.gmem_tiled_copy_indices,
            self.gmem_tiled_copy_mask,
            self.gmem_tiled_copy_lse,
            tiled_mma_qk,
            tiled_mma_pv,
            tile_sched_params,
            TileScheduler,
            SharedStorage,
            softmax_scale_log2,
        ).launch(
            grid=grid_dim,
            block=[self.num_threads, 1, 1],
            stream=stream,
            min_blocks_per_mp=1,
        )

    def make_and_init_load_q_pipeline(self, load_q_mbar_ptr, stages: int):
        load_q_producer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread, 1,
        )
        load_q_consumer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread,
            self.num_warps_per_warp_group * 2,
        )
        return pipeline.PipelineTmaAsync.create(
            barrier_storage=load_q_mbar_ptr,
            num_stages=stages,
            producer_group=load_q_producer_group,
            consumer_group=load_q_consumer_group,
            tx_count=self.tma_q_bytes,
            defer_sync=True,
        ).make_participants()

    def make_and_init_load_kv_pipeline(self, load_kv_mbar_ptr, stages, is_last: bool = False):
        load_kv_producer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread, self.num_threads_per_warp_group,
        )
        load_kv_consumer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread,
            self.num_mma_warp_groups * self.num_threads_per_warp_group,
        )
        return pipeline.PipelineCpAsync.create(
            barrier_storage=load_kv_mbar_ptr,
            num_stages=stages,
            producer_group=load_kv_producer_group,
            consumer_group=load_kv_consumer_group,
            defer_sync=(not is_last),
        ).make_participants()

    @cute.jit
    def compute_kv_offsets(
        self,
        indices_frag: cute.Tensor,
        offsets_frag: cute.Tensor,
        kv_stride: cutlass.Int64,
        indices_stage: cutlass.Constexpr[int],
        offsets_stage: cutlass.Constexpr[int],
    ):
        bytes_per_elem = self.dtype.width // 8
        assert(cute.size(offsets_frag, mode=[0]) == self.kv_thread_per_row)
        mask = cute.arch.WARP_SIZE - self.kv_thread_per_row
        clamp = cute.arch.WARP_SIZE - 1
        mask_and_clamp = mask << 8 | clamp
        assert(cute.size(indices_frag, mode=[0]) == 1)
        offset = cute.assume(indices_frag[0, indices_stage] * kv_stride * bytes_per_elem, divby=16 // bytes_per_elem)
        for iter_n in cutlass.range_constexpr(cute.size(offsets_frag, mode=[0])):
            offsets_frag[iter_n, offsets_stage] = cute.arch.shuffle_sync(offset, iter_n, mask_and_clamp=mask_and_clamp)

    @cute.jit
    def load_kv(
        self,
        gmem_int_ptr: cutlass.Int64,
        smem_ptrs_frag: cute.Tensor,
        gmem_tiled_copy_atom_KV: cute.CopyAtom,
        offsets_frag: cute.Tensor,
        handle: ImmutableResourceHandle,
        offsets_stage: cutlass.Constexpr[int],
    ):
        smem_col_stride = self.smem_col_stride
        smem_stage_stride = self.smem_stage_stride
        num_rows = cute.size(offsets_frag, mode=[0])
        assert(num_rows == self.kv_thread_per_row)
        lane_idx = cute.arch.lane_idx()
        last_dim_offset = (lane_idx % self.kv_thread_per_row) * 16
        kv_copy_atom_layout = cute.make_layout(8)
        pred_tensor = cute.make_rmem_tensor_like(kv_copy_atom_layout, cutlass.Boolean)
        smem_stage_offset = handle.index * smem_stage_stride
        for row in cutlass.range_constexpr(num_rows):
            pred_tensor.fill(offsets_frag[row, offsets_stage] >= 0)
            offset = offsets_frag[row, offsets_stage] + last_dim_offset
            ptr0 = cute.make_ptr(self.dtype, gmem_int_ptr + offset, cute.AddressSpace.gmem, assumed_align=16)
            smem_ptr0 = cute.make_ptr(self.dtype, smem_ptrs_frag[row] + smem_stage_offset, cute.AddressSpace.smem, assumed_align=16)
            slice0 = cute.make_tensor(ptr0, kv_copy_atom_layout)
            smem_slice0 = cute.make_tensor(smem_ptr0, kv_copy_atom_layout)
            cute.copy(gmem_tiled_copy_atom_KV, slice0, smem_slice0, pred=pred_tensor)
            ptr1 = ptr0 + 8 * self.kv_thread_per_row
            smem_ptr1 = smem_ptr0 + smem_col_stride // 2
            slice1 = cute.make_tensor(ptr1, kv_copy_atom_layout)
            smem_slice1 = cute.make_tensor(smem_ptr1, kv_copy_atom_layout)
            cute.copy(gmem_tiled_copy_atom_KV, slice1, smem_slice1, pred=pred_tensor)

    @cute.jit
    def load(
        self,
        mQ: cute.Tensor,
        mK: cute.Tensor,
        mV: cute.Tensor,
        mCuSeqlensQ: cute.Tensor,
        mIndices: cute.Tensor,
        mUniqueCounts: cute.Tensor,
        sQ: cute.Tensor,
        sK: cute.Tensor,
        sV: cute.Tensor,
        tma_atom_Q: cute.CopyAtom,
        gmem_tiled_copy_atom_KV: cute.CopyAtom,
        gmem_tiled_copy_indices: cute.TiledCopy,
        pipeline_q_producer: PipelineProducer,
        pipeline_k_producer: PipelineProducer,
        pipeline_v_producer: PipelineProducer,
        mbar_ptr_O: cute.Pointer,
        TileSchedulerCls: cutlass.Constexpr[Callable],
    ):
        warp_idx_in_wg = cute.arch.make_warp_uniform(cute.arch.warp_idx()) % 4
        tile_scheduler = TileSchedulerCls()
        work_idx = Int32(0)
        work_tile, global_block_offset = tile_scheduler.initial_work_tile_info()
        while work_tile.is_valid_tile:
            m_block, head_idx, batch_idx, _ = work_tile.tile_idx
            offset_q = mCuSeqlensQ[batch_idx]
            mQ_cur = cute.domain_offset(((None, offset_q), None, None), mQ)[None, None, head_idx]
            gQ = cute.local_tile(mQ_cur, (self.tile_m, self.hdim), (m_block, 0))
            tQsQ, tQgQ = cpasync.tma_partition(
                tma_atom_Q,
                0,
                cute.make_layout(1),
                cute.group_modes(sQ, 0, 2),
                cute.group_modes(gQ, 0, 2),
            )

            tidx, _, _ = cute.arch.thread_idx()

            n_block_counts = mUniqueCounts[global_block_offset]
            indices_cur = mIndices[offset_q + m_block * self.unique_pack_factor, None]
            indices_view = cute.make_tensor(indices_cur.iterator, cute.make_layout((self.tile_n, self.unique_pack_factor * self.topk // self.tile_n)))

            indices_thr_copy = gmem_tiled_copy_indices.get_slice(tidx % self.num_threads_per_warp_group)
            thr_gIndices = indices_thr_copy.partition_S(indices_view)
            indices_layout = thr_gIndices[None, None, 0].layout
            indices_staged_layout = cute.flat_product(indices_layout, cute.make_layout(2))
            indices_frag = cute.make_rmem_tensor_like(indices_staged_layout, dtype=thr_gIndices.iterator.dtype)
            indices_frag_view = cute.group_modes(indices_frag, 0, 2)

            cute.autovec_copy(thr_gIndices[None, None, 0], indices_frag[None, None, 0])

            mK_cur = mK[None, None, head_idx]
            mV_cur = mV[None, None, head_idx]
            mK_int_ptr = mK_cur.iterator.toint()
            mV_int_ptr = mV_cur.iterator.toint()

            sK_int_ptr = sK.iterator.toint()
            sV_int_ptr = sV.iterator.toint()

            sK_ptrs_frag = cute.make_rmem_tensor(8, cutlass.Int32)
            sV_ptrs_frag = cute.make_rmem_tensor(8, cutlass.Int32)
            for row in cutlass.range_constexpr(cute.size(sK_ptrs_frag)):
                sK_offset = sK.layout((row + (tidx // self.kv_thread_per_row) * 8, (tidx % self.kv_thread_per_row) * 8, 0))
                sK_offset_swizzle = sK_offset ^ ((sK_offset & self.yyy_msk) >> self.shift)
                sK_ptrs_frag[row] = sK_int_ptr + sK_offset_swizzle * 2
                sV_ptrs_frag[row] = sV_int_ptr + sK_offset_swizzle * 2

            offsets_frag = cute.make_rmem_tensor((8, 2), cutlass.Int64)

            if n_block_counts > 1:
                cute.autovec_copy(thr_gIndices[None, None, 1], indices_frag[None, None, 1])

            self.compute_kv_offsets(indices_frag_view, offsets_frag, mK.stride[0], indices_stage=0, offsets_stage=0)
            k_handle = pipeline_k_producer.acquire_and_advance()
            self.load_kv(mK_int_ptr, sK_ptrs_frag, gmem_tiled_copy_atom_KV, offsets_frag, k_handle, offsets_stage=0)
            k_handle.commit()

            if warp_idx_in_wg == 0:
                q_handle = pipeline_q_producer.acquire_and_advance()
                cute.copy(tma_atom_Q, tQgQ, tQsQ, tma_bar_ptr=q_handle.barrier)

            cute.arch.mbarrier_wait(mbar_ptr_O, (work_idx + 1) % 2)

            v_handle = pipeline_v_producer.acquire_and_advance()
            self.load_kv(mV_int_ptr, sV_ptrs_frag, gmem_tiled_copy_atom_KV, offsets_frag, v_handle, offsets_stage=0)
            v_handle.commit()

            for n_block in cutlass.range(2, n_block_counts - 1, 2, unroll=0):
                cute.autovec_copy(thr_gIndices[None, None, n_block], indices_frag[None, None, 0])
                self.compute_kv_offsets(indices_frag_view, offsets_frag, mK.stride[0], indices_stage=1, offsets_stage=1)
                k_handle = pipeline_k_producer.acquire_and_advance()
                self.load_kv(mK_int_ptr, sK_ptrs_frag, gmem_tiled_copy_atom_KV, offsets_frag, k_handle, offsets_stage=1)
                k_handle.commit()
                v_handle = pipeline_v_producer.acquire_and_advance()
                self.load_kv(mV_int_ptr, sV_ptrs_frag, gmem_tiled_copy_atom_KV, offsets_frag, v_handle, offsets_stage=1)
                v_handle.commit()

                cute.autovec_copy(thr_gIndices[None, None, n_block + 1], indices_frag[None, None, 1])
                self.compute_kv_offsets(indices_frag_view, offsets_frag, mK.stride[0], indices_stage=0, offsets_stage=0)
                k_handle = pipeline_k_producer.acquire_and_advance()
                self.load_kv(mK_int_ptr, sK_ptrs_frag, gmem_tiled_copy_atom_KV, offsets_frag, k_handle, offsets_stage=0)
                k_handle.commit()
                v_handle = pipeline_v_producer.acquire_and_advance()
                self.load_kv(mV_int_ptr, sV_ptrs_frag, gmem_tiled_copy_atom_KV, offsets_frag, v_handle, offsets_stage=0)
                v_handle.commit()
            
            if n_block_counts > 1:
                if n_block_counts % 2 == 1:
                    cute.autovec_copy(thr_gIndices[None, None, n_block_counts - 1], indices_frag[None, None, 0])
                self.compute_kv_offsets(indices_frag_view, offsets_frag, mK.stride[0], indices_stage=1, offsets_stage=1)
                k_handle = pipeline_k_producer.acquire_and_advance()
                self.load_kv(mK_int_ptr, sK_ptrs_frag, gmem_tiled_copy_atom_KV, offsets_frag, k_handle, offsets_stage=1)
                k_handle.commit()
                v_handle = pipeline_v_producer.acquire_and_advance()
                self.load_kv(mV_int_ptr, sV_ptrs_frag, gmem_tiled_copy_atom_KV, offsets_frag, v_handle, offsets_stage=1)
                v_handle.commit()
                if n_block_counts % 2 == 1:
                    self.compute_kv_offsets(indices_frag_view, offsets_frag, mK.stride[0], indices_stage=0, offsets_stage=0)
                    k_handle = pipeline_k_producer.acquire_and_advance()
                    self.load_kv(mK_int_ptr, sK_ptrs_frag, gmem_tiled_copy_atom_KV, offsets_frag, k_handle, offsets_stage=0)
                    k_handle.commit()
                    v_handle = pipeline_v_producer.acquire_and_advance()
                    self.load_kv(mV_int_ptr, sV_ptrs_frag, gmem_tiled_copy_atom_KV, offsets_frag, v_handle, offsets_stage=0)
                    v_handle.commit()

            work_idx = work_idx + 1
            tile_scheduler.prefetch_next_work()
            tile_scheduler.advance_to_next_work()
            work_tile, global_block_offset = tile_scheduler.get_current_work()

    @staticmethod
    @cute.jit
    def gemm(tiled_mma, A, B, C, zero_init):
        mma_atom = cute.make_mma_atom(tiled_mma.op)
        mma_atom.set(warpgroup.Field.ACCUMULATE, not zero_init)
        for k_block_idx in cutlass.range(cute.size(A, mode=[2]), unroll_full=True):
            cute.gemm(
                mma_atom,
                C,
                A[None, None, k_block_idx],
                B[None, None, k_block_idx],
                C,
            )
            mma_atom.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, True)
    
    @staticmethod
    @cute.jit
    def mask(
        acc_qk: cute.Tensor,
        mask: cute.Tensor,
    ):
        acc_qk_row_col = cute_utils.reshape_acc_to_mn(acc_qk)
        for m in cutlass.range_constexpr(cute.size(acc_qk_row_col, mode=[0])):
            thr_mask = mask[m]
            for n in cutlass.range_constexpr(cute.size(acc_qk_row_col, mode=[1])):
                if (thr_mask & (1 << n)) == 0:
                    acc_qk_row_col[m, n] = -cutlass.Float32.inf

    @cute.jit
    def epilogue(
        self,
        acc_O: cute.Tensor,
        lse: cute.Tensor,
        mO: cute.Tensor,
        mLSE: cute.Tensor,
        sO: cute.Tensor,
        offset: cutlass.Int32,
        seqlen: cutlass.Int32,
        mbar_ptr_O: cute.Pointer,
        gmem_tiled_copy_lse: cute.TiledCopy,
        gmem_tiled_copy_O: cute.TiledCopy,
        lse_tensor_logical_layout: cute.Layout,
        tiled_mma: cute.TiledMma,
        tidx: Int32,
        m_block: Int32,
        head_idx: Int32,
        batch_idx: Int32,
    ):
        # store acc_O
        rO = cute.make_fragment_like(acc_O, self.dtype)
        rO.store(acc_O.load().to(self.dtype))
        # Make sure all threads have finished reading V
        cute.arch.barrier(
            barrier_id=int(NamedBarrierFwd.Epilogue), number_of_threads=self.num_epilogue_threads
        )
        smem_copy_atom_O = cute.make_copy_atom(
            cute.nvgpu.warp.StMatrix8x8x16bOp(transpose=False, num_matrices=4),
            self.dtype,
        )
        smem_thr_copy_O = cute.make_tiled_copy_C(smem_copy_atom_O, tiled_mma).get_slice(tidx)
        taccOrO = smem_thr_copy_O.retile(rO)
        taccOsO = smem_thr_copy_O.partition_D(sO)
        # copy acc O from rmem to smem with the smem copy atom
        cute.copy(smem_copy_atom_O, taccOrO, taccOsO)

        mLSE_cur = cute.domain_offset(((None, offset), None), mLSE)[None, head_idx]
        gLSE = cute.local_tile(mLSE_cur, (self.tile_m,), (m_block,))
        gmem_thr_copy_lse = gmem_tiled_copy_lse.get_slice(tidx // 4)
        gLSE_view = cute.group_modes(cute.composition(gLSE, lse_tensor_logical_layout), 0, 3)
        thr_gLSE = gmem_thr_copy_lse.partition_D(gLSE_view)
        thr_mma = tiled_mma.get_slice(tidx)
        caccO = cute.make_identity_tensor((self.tile_m, self.hdim))
        taccOcO = thr_mma.partition_C(caccO)
        taccOcO_row = cute_utils.reshape_acc_to_mn(taccOcO)[None, 0]
        for row in cutlass.range_constexpr(cute.size(taccOcO_row, mode=[0])):
            if (taccOcO_row[row][0] < self.qhead_per_kvhead * seqlen - m_block * self.tile_m) and tidx % 4 == 0:
                thr_gLSE[row] = lse[row]

        mO_cur = cute.domain_offset(((None, offset), None, None), mO)[None, None, head_idx]
        gO = cute.local_tile(mO_cur, (self.tile_m, self.hdim), (m_block, 0))
        # sync to make sure all smem stores are done
        cute.arch.barrier(
            barrier_id=int(NamedBarrierFwd.Epilogue),
            number_of_threads=self.num_epilogue_threads,
        )
        gmem_thr_copy_O = gmem_tiled_copy_O.get_slice(tidx)
        tOsO = gmem_thr_copy_O.partition_S(sO)
        tOgO = gmem_thr_copy_O.partition_D(gO)
        tOrO = cute.make_fragment_like(tOsO, self.dtype)
        # load acc O from smem to rmem for wider vectorization
        cute.autovec_copy(tOsO, tOrO)

        cute.arch.nvvm_wrappers.fence_view_async_shared()
        cute.arch.mbarrier_arrive(mbar_ptr_O)

        cO = cute.make_identity_tensor((self.tile_m, self.hdim))
        tOcO = gmem_thr_copy_O.partition_S(cO)
        tOcO_row = tOcO[0, None, 0]
        for row in cutlass.range_constexpr(cute.size(tOcO_row, mode=[0])):
            if tOcO_row[row][0] < self.qhead_per_kvhead * seqlen - m_block * self.tile_m:
                cute.autovec_copy(tOrO[None, row, None], tOgO[None, row, None])

    @cute.jit
    def mma(
        self,
        tiled_mma_qk: cute.TiledMma,
        tiled_mma_pv: cute.TiledMma,
        mO: cute.Tensor,
        mLSE: cute.Tensor,
        mCuSeqlensQ: cute.Tensor,
        mUniqueCounts: cute.Tensor,
        mQmask: cute.Tensor,
        sQ: cute.Tensor,
        sK: cute.Tensor,
        sVt: cute.Tensor,
        sO: cute.Tensor,
        mask_tensor_layout: cute.Layout,
        lse_tensor_logical_layout: cute.Layout,
        pipeline_q_consumer: PipelineConsumer,
        pipeline_k_consumer: PipelineConsumer,
        pipeline_v_consumer: PipelineConsumer,
        mbar_ptr_O: cute.Pointer,
        gmem_tiled_copy_O: cute.TiledCopy,
        gmem_tiled_copy_lse: cute.TiledCopy,
        gmem_tiled_copy_mask: cute.TiledCopy,
        tidx: Int32,
        softmax_scale_log2: Float32,
        TileSchedulerCls: cutlass.Constexpr[Callable],
    ):
        thr_mma_qk = tiled_mma_qk.get_slice(tidx)
        tSsQ = thr_mma_qk.partition_A(sQ)
        tSsK = thr_mma_qk.partition_B(sK)
        tSrQ = thr_mma_qk.make_fragment_A(tSsQ)
        tSrK = thr_mma_qk.make_fragment_B(tSsK)

        thr_mma_pv = tiled_mma_pv.get_slice(tidx)
        tOsVt = thr_mma_pv.partition_B(sVt)
        tOrVt = thr_mma_pv.make_fragment_B(tOsVt)
        tOrP = thr_mma_pv.make_fragment_A(thr_mma_pv.partition_shape_A((self.tile_m, self.tile_n)))
        acc_O = thr_mma_pv.make_fragment_C(thr_mma_pv.partition_shape_C((self.tile_m, self.hdim)))

        thr_mask_copy = gmem_tiled_copy_mask.get_slice(tidx)

        warp_group_idx = cute.arch.make_warp_uniform(tidx // self.num_threads_per_warp_group)
        if warp_group_idx == 0:
            cute.arch.barrier_arrive(
                barrier_id=int(NamedBarrierFwd.WarpSchedulerWG1),
                number_of_threads=2 * self.num_threads_per_warp_group,
            )

        tile_scheduler = TileSchedulerCls()
        work_tile, global_block_offset = tile_scheduler.initial_work_tile_info()

        softmax = Softmax.create(
            softmax_scale_log2,
            num_rows=acc_O.shape[0][1] * acc_O.shape[1],
        )

        while work_tile.is_valid_tile:
            m_block, head_idx, batch_idx, _ = work_tile.tile_idx
            offset_q = mCuSeqlensQ[batch_idx]
            seqlen = mCuSeqlensQ[batch_idx + 1] - offset_q

            mask_cur = cute.domain_offset((offset_q + m_block * self.unique_pack_factor, None), mQmask)
            mask_cur_view = cute.make_tensor(mask_cur.iterator, mask_tensor_layout)
            thr_gMask = thr_mask_copy.partition_S(mask_cur_view)
            mask_reg = cute.make_rmem_tensor_like(thr_gMask[None, None, 0])

            n_block_counts = mUniqueCounts[global_block_offset]
            q_handle = pipeline_q_consumer.wait_and_advance()

            acc_qk = thr_mma_qk.make_fragment_C(thr_mma_qk.partition_shape_C((self.tile_m, self.tile_n)))
            cute.autovec_copy(thr_gMask[None, None, 0], mask_reg)
            k_handle = pipeline_k_consumer.wait_and_advance()
            cute.nvgpu.warpgroup.fence()
            self.gemm(tiled_mma_qk, tSrQ, tSrK[None, None, None, k_handle.index], acc_qk, zero_init=True)
            cute.nvgpu.warpgroup.commit_group()
            cute.nvgpu.warpgroup.wait_group(0)
            k_handle.release()
            self.mask(acc_qk, mask_reg)
            row_scale = softmax.online_softmax(acc_qk, is_first=True)
            acc_qk_reshape = cute_utils.reshape_acc_to_frgA(acc_qk)
            tOrP.store(acc_qk_reshape.load().to(self.dtype))

            O_should_accum = False
            for n_block in cutlass.range(n_block_counts - 1, unroll=0):
                cute.autovec_copy(thr_gMask[None, None, n_block + 1], mask_reg)
                softmax.rescale_O(acc_O, row_scale)
                k_handle = pipeline_k_consumer.wait_and_advance()
                cute.arch.barrier(
                    barrier_id=int(NamedBarrierFwd.WarpSchedulerWG1) + warp_group_idx,
                    number_of_threads=2 * self.num_threads_per_warp_group,
                )
                cute.nvgpu.warpgroup.fence()
                self.gemm(tiled_mma_qk, tSrQ, tSrK[None, None, None, k_handle.index], acc_qk, zero_init=True)
                cute.nvgpu.warpgroup.commit_group()
                v_handle = pipeline_v_consumer.wait_and_advance()
                cute.nvgpu.warpgroup.fence()
                self.gemm(tiled_mma_pv, tOrP, tOrVt[None, None, None, v_handle.index], acc_O, zero_init=not O_should_accum)
                cute.nvgpu.warpgroup.commit_group()
                cute.arch.barrier_arrive(
                    barrier_id=int(NamedBarrierFwd.WarpSchedulerWG1) + 1 - warp_group_idx,
                    number_of_threads=2 * self.num_threads_per_warp_group,
                )
                cute.nvgpu.warpgroup.wait_group(1)
                k_handle.release()
                self.mask(acc_qk, mask_reg)
                row_scale = softmax.online_softmax(acc_qk)
                cute.nvgpu.warpgroup.wait_group(0)
                v_handle.release()
                acc_qk_reshape = cute_utils.reshape_acc_to_frgA(acc_qk)
                tOrP.store(acc_qk_reshape.load().to(self.dtype))
                O_should_accum = True

            q_handle.release()

            softmax.rescale_O(acc_O, row_scale)
            v_handle = pipeline_v_consumer.wait_and_advance()
            cute.nvgpu.warpgroup.fence()
            self.gemm(tiled_mma_pv, tOrP, tOrVt[None, None, None, v_handle.index], acc_O, zero_init=not O_should_accum)
            cute.nvgpu.warpgroup.commit_group()
            cute.nvgpu.warpgroup.wait_group(0)
            v_handle.release()

            row_scale = softmax.finalize()
            softmax.rescale_O(acc_O, row_scale)

            self.epilogue(
                acc_O,
                softmax.row_sum,
                mO,
                mLSE,
                sO,
                offset_q,
                seqlen,
                mbar_ptr_O,
                gmem_tiled_copy_lse,
                gmem_tiled_copy_O,
                lse_tensor_logical_layout,
                tiled_mma_pv,
                tidx,
                m_block,
                head_idx,
                batch_idx,
            )

            tile_scheduler.prefetch_next_work()
            tile_scheduler.advance_to_next_work()
            work_tile, global_block_offset = tile_scheduler.get_current_work()
    
    @cute.kernel
    def kernel(
        self,
        mQ: cute.Tensor,
        mK: cute.Tensor,
        mV: cute.Tensor,
        mO: cute.Tensor,
        mLSE: cute.Tensor,
        mCuSeqlensQ: cute.Tensor,
        mIndices: cute.Tensor,
        mUniqueCounts: cute.Tensor,
        mQmask: cute.Tensor,
        tma_atom_Q: cute.CopyAtom,
        sQ_layout: cute.ComposedLayout,
        sK_layout: cute.ComposedLayout,
        sV_layout: cute.ComposedLayout,
        sO_layout: cute.ComposedLayout,
        mask_tensor_layout: cute.Layout,
        lse_tensor_logical_layout: cute.Layout,
        gmem_tiled_copy_atom_KV: cute.CopyAtom,
        gmem_tiled_copy_O: cute.TiledCopy,
        gmem_tiled_copy_indices: cute.TiledCopy,
        gmem_tiled_copy_mask: cute.TiledCopy,
        gmem_tiled_copy_lse: cute.TiledCopy,
        tiled_mma_qk: cute.TiledMma,
        tiled_mma_pv: cute.TiledMma,
        tile_sched_params: cute_utils.ParamsBase,
        TileScheduler: cutlass.Constexpr[Callable],
        SharedStorage: cutlass.Constexpr[Callable],
        softmax_scale_log2: cutlass.Float32,
    ):

        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        if warp_idx == 0:
            cpasync.prefetch_descriptor(tma_atom_Q)

        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)

        mbar_ptr_O = storage.mbar_ptr_O.data_ptr()
        if warp_idx == 0:
            cute.arch.mbarrier_init(
                mbar_ptr_O, self.num_mma_threads,
            )

        pipeline_q_producer, pipeline_q_consumer = self.make_and_init_load_q_pipeline(storage.mbar_ptr_Q.data_ptr(), self.q_stages)
        pipeline_k_producer, pipeline_k_consumer = self.make_and_init_load_kv_pipeline(storage.mbar_ptr_K.data_ptr(), self.k_stages, is_last=False)
        pipeline_v_producer, pipeline_v_consumer = self.make_and_init_load_kv_pipeline(storage.mbar_ptr_V.data_ptr(), self.v_stages, is_last=True)
        sQ = storage.sQ.get_tensor(sQ_layout.outer, swizzle=sQ_layout.inner)
        sK = storage.sK.get_tensor(sK_layout.outer, swizzle=sK_layout.inner)
        sV = storage.sV.get_tensor(sV_layout.outer, swizzle=sV_layout.inner)
        sVt = cute_utils.transpose_view(sV)
        sO = storage.sV.get_tensor(sO_layout.outer, swizzle=sO_layout.inner, dtype=self.dtype)

        TileSchedulerCls = partial(TileScheduler.create, tile_sched_params)

        if warp_idx < 4:
            cute.arch.setmaxregister_decrease(self.num_producer_regs)
            self.load(
                mQ,
                mK,
                mV,
                mCuSeqlensQ,
                mIndices,
                mUniqueCounts,
                sQ,
                sK,
                sV,
                tma_atom_Q,
                gmem_tiled_copy_atom_KV,
                gmem_tiled_copy_indices,
                pipeline_q_producer,
                pipeline_k_producer,
                pipeline_v_producer,
                mbar_ptr_O,
                TileSchedulerCls,
            )
        else:
            cute.arch.setmaxregister_increase(self.num_mma_regs)
            tidx, _, _ = cute.arch.thread_idx()
            tidx = tidx - 128
            self.mma(
                tiled_mma_qk,
                tiled_mma_pv,
                mO,
                mLSE,
                mCuSeqlensQ,
                mUniqueCounts,
                mQmask,
                sQ,
                sK,
                sVt,
                sO,
                mask_tensor_layout,
                lse_tensor_logical_layout,
                pipeline_q_consumer,
                pipeline_k_consumer,
                pipeline_v_consumer,
                mbar_ptr_O,
                gmem_tiled_copy_O,
                gmem_tiled_copy_lse,
                gmem_tiled_copy_mask,
                tidx,
                softmax_scale_log2,
                TileSchedulerCls,
            )
