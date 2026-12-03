#pragma once

#include "structs.h"

namespace topk_select_hcu {

void run_topk_select_kernel(const TopkSelectArgs& args, bool bf16, bool index64, uint64_t* partials, int parts);

}  // namespace topk_select_hcu
