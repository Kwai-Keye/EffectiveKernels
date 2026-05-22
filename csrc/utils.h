#pragma once

#define DISPATCH_PACKED_SORT(max_model_len, PACKED_SORT, ...)   \
    if (max_model_len < 16777216) {                             \
        static constexpr bool PACKED_SORT = true;               \
        __VA_ARGS__                                             \
    } else {                                                    \
        static constexpr bool PACKED_SORT = false;              \
        __VA_ARGS__                                             \
    }


#define DISPATCH_PAGE_TABLE(page_table, HAS_PAGETABLE, ...)  \
    if (page_table == nullptr) {                             \
        static constexpr bool HAS_PAGETABLE = false;         \
        __VA_ARGS__                                          \
    } else {                                                 \
        static constexpr bool HAS_PAGETABLE = true;          \
        __VA_ARGS__                                          \
    }
