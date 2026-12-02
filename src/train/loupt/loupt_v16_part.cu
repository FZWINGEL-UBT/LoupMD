// One part of V16's layout shapes in its own translation unit (-DLOUPT_V16_PART=0..7), so the parts compile in
// parallel: src/train/loupt/build.sh. loupt.cu is then built with -DLOUPT_V16_SPLIT and calls tc_v16_pick_p0..7.
#ifndef LOUPT_V16_PART
#error "build with -DLOUPT_V16_PART=<0..7>"
#endif
#include "loupt_v16_go.cuh"
