#include "topk_select_hcu.h"
#include "streaming.cuh"

namespace topk_select_hcu {

template <class Word, class Index, int K>
void launch_shape(const TopkSelectArgs& args, void* lists, ClusterState* state, int parts, bool single_wave) {
    if (parts > 1)
        launch_streaming<Word, Index, K, 256, false, true>(args, lists, state, parts);
    else if (single_wave)
        launch_streaming<Word, Index, K, 256, true, false>(args, nullptr, nullptr, 1);
    else
        launch_streaming<Word, Index, K, 128, false, false>(args, nullptr, nullptr, 1);
}

template <class Word, class Index>
void launch(const TopkSelectArgs& args, void* lists, ClusterState* state, int parts, bool single_wave) {
    if (args.topk <= 128)
        launch_shape<Word, Index, 128>(args, lists, state, parts, single_wave);
    else if (args.topk <= 512)
        launch_shape<Word, Index, 512>(args, lists, state, parts, single_wave);
    else if (args.topk <= 1024)
        launch_shape<Word, Index, 1024>(args, lists, state, parts, single_wave);
    else if (args.topk <= 2048)
        launch_shape<Word, Index, 2048>(args, lists, state, parts, single_wave);
    else
        launch_shape<Word, Index, 4096>(args, lists, state, parts, single_wave);
}

void run_topk_select_kernel(const TopkSelectArgs& args, bool bf16, bool index64, void* lists,
                            ClusterState* state, int parts, bool single_wave) {
    if (bf16) {
        if (index64)
            launch<uint16_t, int64_t>(args, lists, state, parts, single_wave);
        else
            launch<uint16_t, int32_t>(args, lists, state, parts, single_wave);
    } else {
        if (index64)
            launch<uint32_t, int64_t>(args, lists, state, parts, single_wave);
        else
            launch<uint32_t, int32_t>(args, lists, state, parts, single_wave);
    }
}

} // namespace topk_select_hcu
