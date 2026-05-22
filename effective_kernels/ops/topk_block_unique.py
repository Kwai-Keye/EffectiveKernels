"""
TopK Block Unique Operation

Efficiently computes unique values from top-k results across blocks.
"""

import torch
from typing import Tuple, Optional

from effective_kernels import _C

def topk_block_unique(
    topk_vals: torch.Tensor,
    seqlens: torch.Tensor,
    topk_block,
    max_seq_len,
    max_model_len,
    page_table: Optional[torch.Tensor] = None,
    is_sorted: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    
    topk = topk_vals.size(1)

    unique_vals, qmask, block_counts = _C.topk_block_unique(
        topk_vals, seqlens, page_table, topk_block, max_seq_len, max_model_len, is_sorted,
    )
    
    return unique_vals, qmask, block_counts

__all__ = ["topk_block_unique"]
