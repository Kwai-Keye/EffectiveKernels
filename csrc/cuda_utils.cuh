#pragma once

#include <cuda_runtime.h>

template <typename T>
__device__ T warp_prefix_sum(T val, int lane_id) {
    T sum = val;
    for (int i = 1; i <= 16; i *= 2) {
        int peer_val = __shfl_up_sync(0xffffffff, sum, i);
        if (i <= lane_id) {
            sum += peer_val;
        }
    }
    return sum;
}