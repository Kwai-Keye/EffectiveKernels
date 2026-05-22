#include "../topk_block_unique.cuh"

namespace effective_kernels {

template void run_topk_block_unique_kernel<256, 16, 2048>(const int*, const int*, const int*, int*, int*, int*, int, int, int, int, int, cudaStream_t);

} // namespace effective_kernels