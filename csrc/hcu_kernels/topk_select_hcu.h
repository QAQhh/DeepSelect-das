#pragma once

#include "structs.h"

namespace topk_select_hcu {

struct ClusterState {
    unsigned scores_done, columns_done, ready;
    unsigned pivot, quota, split;
};

void run_topk_select_kernel(const TopkSelectArgs& args, bool bf16, bool index64, void* lists,
                            ClusterState* state, int parts, bool single_wave);

} // namespace topk_select_hcu
