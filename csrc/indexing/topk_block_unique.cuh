#pragma once

#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_scan.cuh>

#include "../cuda_utils.cuh"
#include "../utils.h"

namespace effective_kernels {

template <int THREADS, int TOPK_M, int TOPK_N, int TOPK, bool PACKED_SORT, bool HAS_PAGETABLE>
class TopKBlockUnique {
public:
    static constexpr int ITEMS_PER_THREAD = (TOPK_N * TOPK_M) / THREADS;
    static_assert(TOPK_N % 4 == 0);
    static constexpr int THREADS_PER_ROW = TOPK_N / 4;
    static_assert(THREADS_PER_ROW == 8 || THREADS_PER_ROW == 16 || THREADS_PER_ROW % 32 == 0);
    static_assert(THREADS % THREADS_PER_ROW == 0);
    static constexpr int THREADS_ROW_STRIDE = THREADS / THREADS_PER_ROW;
    static_assert(TOPK_M % THREADS_ROW_STRIDE == 0);
    static constexpr int LOAD_ITER = TOPK_M / THREADS_ROW_STRIDE;
    static constexpr int VEC_SIZE = 16 / sizeof(int);
    static constexpr int WARPS = THREADS / 32;
    static constexpr int PADDING = (ITEMS_PER_THREAD * THREADS) >> 5;
    static constexpr int ATTN_BLOCK_N = 128;
    static constexpr int MAX_MASK_ELEMS = (TOPK_M * TOPK_N) / 32;
    static constexpr int MASK_SMEM_STRIDE = (TOPK_M * 4);
    static constexpr int MASK_SMEM_PADDING = (TOPK_M * MAX_MASK_ELEMS) >> 5;
    static constexpr int UNIQUE_STRIDE = TOPK + (TOPK / TOPK_N) * 128;
    static constexpr int MASK_STRIDE = std::max(TOPK, TOPK_M * TOPK / 32) + (TOPK / TOPK_N) * MASK_SMEM_STRIDE;
    static constexpr uint32_t INVALID_VAL = 0xffffffff;
    static_assert(TOPK % TOPK_N == 0);
    using VecType = __uint128_t;
    using BlockRadixSortT = std::conditional_t<PACKED_SORT,
        cub::BlockRadixSort<uint32_t, THREADS, ITEMS_PER_THREAD>,
        cub::BlockRadixSort<uint32_t, THREADS, ITEMS_PER_THREAD, int>>;
    using BlockScanT = cub::BlockScan<int, THREADS, cub::BLOCK_SCAN_WARP_SCANS, 1, 1>;
    struct SharedStorage {
        typename BlockRadixSortT::TempStorage sort;
        alignas(16) uint32_t qmask[TOPK_M * MAX_MASK_ELEMS + MASK_SMEM_PADDING];
        alignas(16) uint32_t unique_values[ITEMS_PER_THREAD * THREADS + PADDING];
        typename BlockScanT::TempStorage scan;
        alignas(16) uint32_t flags[THREADS];
    };

    __device__ int get_num_m_blocks(const int* seqlens, int batch_start, int lane_id, int batch_size) {
        int batch_id = batch_start + lane_id;
        int seq_start = 0;
        if (batch_id <= batch_size) {
            seq_start = seqlens[batch_id];
        }
        int seq_end = __shfl_down_sync(0xffffffff, seq_start, 1);
        int seqlen = seq_end - seq_start;
        int num_m_blocks = 0;
        if (batch_id < batch_size && lane_id < 31) {
            num_m_blocks = (seqlen + TOPK_M - 1) / TOPK_M;
        }
        return num_m_blocks;
    }
    static constexpr int smem_size = sizeof(SharedStorage);
    __device__ void run(const int* topk_vals, const int* seqlens, const int* page_table, int* unique_vals, int* qmask, int* block_counts, int batch_size, int page_table_stride, int max_seq_len, SharedStorage& shared_storage) {
        int tidx = threadIdx.x;
        int bidx = blockIdx.x;
        int lane_id = tidx & 31;

        int batch_start = 0;
        int num_m_blocks = get_num_m_blocks(seqlens, batch_start, lane_id, batch_size);
        int prefix_m_blocks = warp_prefix_sum(num_m_blocks, lane_id);
        int tile_blocks = __shfl_sync(0xffffffff, prefix_m_blocks, 31);
        int total_m_blocks = tile_blocks;
        while (total_m_blocks <= bidx) {
            batch_start = batch_start + 31;
            if (batch_start >= batch_size) {
                total_m_blocks = bidx + 1;
            } else {
                num_m_blocks = get_num_m_blocks(seqlens, batch_start, lane_id, batch_size);
                prefix_m_blocks = warp_prefix_sum(num_m_blocks, lane_id);
                tile_blocks = __shfl_sync(0xffffffff, prefix_m_blocks, 31);
                total_m_blocks += tile_blocks;
            }
        }
        if (batch_start >= batch_size) return;

        int tile_offset = total_m_blocks - tile_blocks;
        int batch_idx_in_tile = __popc(__ballot_sync(0xffffffff, tile_offset + prefix_m_blocks <= bidx));
        batch_start += batch_idx_in_tile;
        int num_m_blocks_prev = 0;
        if (batch_idx_in_tile > 0) {
            num_m_blocks_prev = __shfl_sync(0xffffffff, prefix_m_blocks, batch_idx_in_tile - 1);
        }

        int block_in_batch = bidx - tile_offset - num_m_blocks_prev;
        int block_row_offset = block_in_batch * TOPK_M;
        int seq_start = seqlens[batch_start];
        int seq_end = seqlens[batch_start + 1];
        int seqlen = seq_end - seq_start;
        int row_limit = seqlen - block_row_offset;
        int row_offset = block_row_offset + seqlens[batch_start];
        topk_vals = topk_vals + row_offset * TOPK;
        unique_vals = unique_vals + row_offset * UNIQUE_STRIDE;
        qmask = qmask + row_offset * MASK_STRIDE;
        block_counts = block_counts + bidx;
        if constexpr (HAS_PAGETABLE) {
            page_table = page_table + static_cast<int64_t>(batch_start) * static_cast<int64_t>(page_table_stride);
        }

        int iter_val_counts = 0;
        int end_bit = 32 - __clz(max_seq_len);

        #pragma unroll 1
        for (int iter = 0; iter < TOPK / TOPK_N; iter++) {
            uint32_t vals[ITEMS_PER_THREAD];
            int indices[ITEMS_PER_THREAD];
            VecType* vals_vec = reinterpret_cast<VecType*>(vals);
            int row_thread_offset = tidx / THREADS_PER_ROW;
            int col_thread_offset = (tidx % THREADS_PER_ROW) * VEC_SIZE;
            int col_block_offset = iter * TOPK_N;
            int offset = row_thread_offset * TOPK + col_block_offset + col_thread_offset;
            #pragma unroll
            for (int i = 0; i < LOAD_ITER; i++) {
                #pragma unroll
                for (int j = 0; j < VEC_SIZE; j++) {
                    vals[i * VEC_SIZE + j] = static_cast<uint32_t>(-1);
                }
                if (row_thread_offset + i * THREADS_ROW_STRIDE < row_limit) {
                    vals_vec[i] = *reinterpret_cast<const VecType*>(&topk_vals[offset]);
                    int ind = i * THREADS_ROW_STRIDE + row_thread_offset;
                    if constexpr (PACKED_SORT) {
                        #pragma unroll
                        for (int j = 0; j < VEC_SIZE; j++) {
                            vals[i * VEC_SIZE + j] = (vals[i * VEC_SIZE + j] | (static_cast<uint32_t>(ind) << 24));
                        }
                    } else {
                        #pragma unroll
                        for (int j = 0; j < VEC_SIZE; j++) {
                            indices[i * VEC_SIZE + j] = ind;
                        }
                    }
                }
                offset += THREADS_ROW_STRIDE * TOPK;
            }

            if constexpr (PACKED_SORT) {
                BlockRadixSortT(shared_storage.sort).Sort(vals, 0, end_bit);
            } else {
                BlockRadixSortT(shared_storage.sort).Sort(vals, indices, 0, end_bit);
            }
            
            int count = 1;
            if constexpr (PACKED_SORT) {
                indices[0] = static_cast<int>(vals[0] >> 24);
                vals[0] = (vals[0] == INVALID_VAL ? vals[0] : (vals[0] & 0x00ffffff));
            }
            #pragma unroll
            for (int i = 1; i < ITEMS_PER_THREAD; i++) {
                if constexpr (PACKED_SORT) {
                    indices[i] = static_cast<int>(vals[i] >> 24);
                    vals[i] = (vals[i] == INVALID_VAL ? vals[i] : (vals[i] & 0x00ffffff));
                }
                if (vals[i] != vals[i - 1]) {
                    count++;
                }
            }

            shared_storage.flags[tidx] = vals[ITEMS_PER_THREAD - 1];
            __syncthreads();
            bool is_same = false;
            if (tidx > 0 && shared_storage.flags[tidx - 1] == vals[0]) {
                count--;
                is_same = true;
            }

            int prefix_count, total_count;
            BlockScanT(shared_storage.scan).ExclusiveSum(count, prefix_count, total_count);

            int total_count_rounded = (total_count + ATTN_BLOCK_N - 1) / ATTN_BLOCK_N * ATTN_BLOCK_N;

            for (int i = tidx; i < TOPK_M * MAX_MASK_ELEMS + MASK_SMEM_PADDING; i += THREADS) {
                shared_storage.qmask[i] = 0;
            }

            __syncthreads();

            int rank = is_same ? prefix_count - 1 : prefix_count;
            int tile_id = rank / ATTN_BLOCK_N;
            int tile_offset0 = (rank % ATTN_BLOCK_N) / 8;
            int tile_offset1 = (rank % ATTN_BLOCK_N) % 8;
            int pos = tile_id * MASK_SMEM_STRIDE + tile_offset1 / 2 + indices[0] * 4;
            if (!is_same) {
                shared_storage.unique_values[(rank >> 5) + rank] = vals[0];
            }

            if (vals[0] != INVALID_VAL) {
                atomicAdd(&shared_storage.qmask[(pos >> 5) + pos], static_cast<uint32_t>(1) << (tile_offset0 * 2 + tile_offset1 % 2));
            }
            #pragma unroll
            for (int i = 1; i < ITEMS_PER_THREAD; i++) {
                if (vals[i] != vals[i - 1]) {
                    rank++;
                    shared_storage.unique_values[(rank >> 5) + rank] = vals[i];
                    tile_id = rank / ATTN_BLOCK_N;
                    tile_offset0 = (rank % ATTN_BLOCK_N) / 8;
                    tile_offset1 = (rank % ATTN_BLOCK_N) % 8;
                }
                pos = tile_id * MASK_SMEM_STRIDE + tile_offset1 / 2 + indices[i] * 4;
                if (vals[i] != INVALID_VAL) {
                    atomicAdd(&shared_storage.qmask[(pos >> 5) + pos], static_cast<uint32_t>(1) << (tile_offset0 * 2 + tile_offset1 % 2));
                }
            }

            __syncthreads();

            for (int i = tidx; i < total_count_rounded; i += THREADS) {
                uint32_t val = 0xffffffff;
                if (i < total_count) {
                    val = shared_storage.unique_values[(i >> 5) + i];
                }
                if constexpr (HAS_PAGETABLE) {
                    if (val != INVALID_VAL) {
                        val = page_table[val];
                    }
                }
                *reinterpret_cast<uint32_t*>(unique_vals + i + iter_val_counts) = val;
            }

            int total_mask = (total_count_rounded / 32) * TOPK_M;
            int iter_mask_counts = (iter_val_counts / 32) * TOPK_M;
            for (int i = tidx; i < total_mask; i += THREADS) {
                uint32_t mask = shared_storage.qmask[(i >> 5) + i];
                *reinterpret_cast<uint32_t*>(qmask + i + iter_mask_counts) = mask;
            }

            iter_val_counts += total_count_rounded;
        }

        *block_counts = iter_val_counts / ATTN_BLOCK_N;
    }
};

template <typename KernelImpl>
__global__ void topk_block_unique_kernel(const int* topk_vals, const int* seqlens, const int* page_table, int* unique_vals, int* qmask, int* block_counts, int batch_size, int page_table_stride, int max_seq_len) {
    KernelImpl kernel;
    extern __shared__ char smem[];
    auto& shared_storage = *reinterpret_cast<typename KernelImpl::SharedStorage*>(smem);
    kernel.run(topk_vals, seqlens, page_table, unique_vals, qmask, block_counts, batch_size, page_table_stride, max_seq_len, shared_storage);
}

template<int THREADS, int TOPK_M, int TOPK>
void run_topk_block_unique_kernel(
    const int* topk_vals, const int* seqlens, const int* page_table, int* unique_vals, int* qmask,
    int* block_counts, int batch_size, int total_seqlen, int page_table_stride, int max_seq_len, int max_model_len, cudaStream_t stream) {
    dim3 grid((total_seqlen + batch_size * (TOPK_M - 1)) / TOPK_M, 1, 1);
    dim3 block(THREADS, 1, 1);
    static_assert(8192 % TOPK_M == 0);
    static constexpr int TOPK_N = 8192 / TOPK_M;
    DISPATCH_PACKED_SORT(max_model_len, PACKED_SORT,
        DISPATCH_PAGE_TABLE(page_table, HAS_PAGETABLE,
            using KernelImpl = TopKBlockUnique<THREADS, TOPK_M, TOPK_N, TOPK, PACKED_SORT, HAS_PAGETABLE>;
            auto kernel_func = &topk_block_unique_kernel<KernelImpl>;
            static constexpr int smem_size = KernelImpl::smem_size;
            if (smem_size >= 48 * 1024) {
                cudaFuncSetAttribute(kernel_func, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size);
            }
            (*kernel_func)<<<grid, block, smem_size, stream>>>(topk_vals, seqlens, page_table, unique_vals, qmask, block_counts, batch_size, page_table_stride, max_seq_len);
        )
    );
}

} // namespace effective_kernels
