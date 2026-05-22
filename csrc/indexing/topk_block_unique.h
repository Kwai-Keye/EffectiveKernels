#pragma once

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>

namespace effective_kernels {

template <int THREADS, int TOPK>
void run_topk_index_sort_kernel(int* topk_vals, int num_rows, int max_seq_len, cudaStream_t stream);

template<int THREADS, int TOPK_BLOCK, int TOPK>
void run_topk_block_unique_kernel(
    const int* topk_vals, const int* seqlens, const int* page_table, int* unique_vals,
    int* qmask, int* block_counts, int batch_size, int total_seqlen, int page_table_stride,
    int max_seq_len, int max_model_len, cudaStream_t stream);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> topk_block_unique(
    const torch::Tensor& topk_vals,      // [total_seqlen, TOPK]
    const torch::Tensor& seqlens,        // [batch_size + 1]
    const std::optional<torch::Tensor>& page_table,
    int topk_block,
    int max_seq_len,
    int max_model_len,
    bool is_sorted
) {
    TORCH_CHECK(topk_vals.is_cuda(), "topk_vals must be a CUDA tensor");
    TORCH_CHECK(seqlens.is_cuda(), "seqlens must be a CUDA tensor");
    TORCH_CHECK(topk_vals.dtype() == torch::kInt32, "topk_vals must be int32");
    TORCH_CHECK(seqlens.dtype() == torch::kInt32, "seqlens must be int32");
    TORCH_CHECK(topk_vals.is_contiguous(), "topk_vals must be contiguous");
    TORCH_CHECK(seqlens.is_contiguous(), "seqlens must be contiguous");

    const int topk = topk_vals.size(1);
    const int total_seqlen = topk_vals.size(0);
    const int batch_size = seqlens.size(0) - 1;

    int page_table_stride = 0;
    int* page_table_ptr = nullptr;
    if (page_table.has_value()) {
        page_table_stride = (*page_table).size(1);
        page_table_ptr = (*page_table).data_ptr<int>();
    }

    auto block_counts = torch::empty({total_seqlen}, topk_vals.options());
    torch::Tensor unique_vals;
    torch::Tensor qmask;

    auto stream = at::cuda::getCurrentCUDAStream().stream();

    if (topk_block == 64 && topk == 128) {
        unique_vals = torch::empty({total_seqlen, topk + 128}, topk_vals.options());
        qmask = torch::empty({total_seqlen, topk * 2 + 256}, topk_vals.options());
        run_topk_block_unique_kernel<256, 64, 128>(
            topk_vals.data_ptr<int>(),
            seqlens.data_ptr<int>(),
            page_table_ptr,
            unique_vals.data_ptr<int>(),
            qmask.data_ptr<int>(),
            block_counts.data_ptr<int>(),
            batch_size,
            total_seqlen,
            page_table_stride,
            max_seq_len,
            max_model_len,
            stream
        );
    } else if (topk_block == 16 && topk == 2048) {
        unique_vals = torch::empty({total_seqlen, topk + 4 * 128}, topk_vals.options());
        qmask = torch::empty({total_seqlen, topk + 4 * 64}, topk_vals.options());
        if (!is_sorted) {
            run_topk_index_sort_kernel<128, 2048>(topk_vals.data_ptr<int>(), total_seqlen, max_seq_len, stream);
        }
        run_topk_block_unique_kernel<256, 16, 2048>(
            topk_vals.data_ptr<int>(),
            seqlens.data_ptr<int>(),
            page_table_ptr,
            unique_vals.data_ptr<int>(),
            qmask.data_ptr<int>(),
            block_counts.data_ptr<int>(),
            batch_size,
            total_seqlen,
            page_table_stride,
            max_seq_len,
            max_model_len,
            stream
        );
    } else {
        TORCH_CHECK(false, "Unsupported configuration: topk_block=", topk_block, ", topk=", topk);
    }

    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "CUDA kernel failed: ", cudaGetErrorString(err));
    return std::make_tuple(unique_vals, qmask, block_counts);
}

} // namespace effective_kernels
