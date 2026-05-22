import torch
from cutlass import Float8E4M3FN, Float16, BFloat16, Float32, Int32

def torch_dtype_to_cutlass(dtype: torch.dtype):
    """Convert torch dtype to cutlass dtype."""
    if dtype == torch.float8_e4m3fn:
        return Float8E4M3FN
    elif dtype == torch.float16:
        return Float16
    elif dtype == torch.bfloat16:
        return BFloat16
    elif dtype == torch.float32:
        return Float32
    elif dtype == torch.int32:
        return Int32
    else:
        raise ValueError(f"Unsupported dtype: {dtype}")