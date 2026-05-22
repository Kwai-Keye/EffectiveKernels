#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <cub/block/block_radix_sort.cuh>

namespace effective_kernels {

template <int BLOCK_THREADS, int ITEMS_PER_THREAD, int TOPK>
class SortTopKByIndexKernel {
public:

  using BlockRadixSortT = typename cub::BlockRadixSort<uint32_t, BLOCK_THREADS, ITEMS_PER_THREAD, cub::NullType, 6>;
  using SharedStorage = typename BlockRadixSortT::TempStorage;
  static_assert(BLOCK_THREADS * ITEMS_PER_THREAD == TOPK);
  static_assert(ITEMS_PER_THREAD % 4 == 0);
  using VecType = __uint128_t;
  static constexpr int VEC_SIZE = 4;
  static constexpr int smem_size = sizeof(SharedStorage);

  __device__ void run(int* topk_vals, int max_seq_len, SharedStorage& shared_storage) {
    int row = blockIdx.x;
    int tidx = threadIdx.x;
    int* sorted_vals = topk_vals + static_cast<int64_t>(row) * TOPK;

    uint32_t keys[ITEMS_PER_THREAD];

    #pragma unroll
    for (int i = 0; i < ITEMS_PER_THREAD; i++) {
      keys[i] = sorted_vals[tidx + i * BLOCK_THREADS];
    }

    int end_bit = 32 - __clz(max_seq_len);
    BlockRadixSortT(shared_storage).SortBlockedToStriped(keys, 0, end_bit);

    #pragma unroll
    for (int i = 0; i < ITEMS_PER_THREAD; i++) {
      sorted_vals[tidx + i * BLOCK_THREADS] = keys[i];
    }
  }
};

template <typename KernelImpl>
__global__ void topk_index_sort_kernel(int* topk_vals, int max_seq_len) {
  KernelImpl kernel;
  extern __shared__ char smem[];
  auto& shared_storage = *reinterpret_cast<typename KernelImpl::SharedStorage*>(smem);
  kernel.run(topk_vals, max_seq_len, shared_storage);
}

template <int THREADS, int TOPK>
void run_topk_index_sort_kernel(int* topk_vals, int num_rows, int max_seq_len, cudaStream_t stream) {
  static_assert(TOPK % THREADS == 0);
  static constexpr int ITEMS_PER_THREAD = TOPK / THREADS;
  dim3 grid(num_rows, 1, 1);
  dim3 block(THREADS, 1, 1);
  using KernelImpl = SortTopKByIndexKernel<THREADS, ITEMS_PER_THREAD, TOPK>;
  auto kernel_func = &topk_index_sort_kernel<KernelImpl>;
  static constexpr int smem_size = KernelImpl::smem_size;
  if (smem_size >= 48 * 1024) {
    cudaFuncSetAttribute(kernel_func, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size);
  }
  (*kernel_func)<<<grid, block, smem_size, stream>>>(topk_vals, max_seq_len);
}

} // effective_kernels