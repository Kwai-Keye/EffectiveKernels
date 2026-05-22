#include "../topk_index_sort.cuh"

namespace effective_kernels {

template void run_topk_index_sort_kernel<32, 128>(int*, int, int, cudaStream_t);

} // namespace effective_kernels