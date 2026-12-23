// A second, larger network in the same program. Rollouts choose their moves with the small fast network and may judge the final
// position with this one: it is asked once per rollout, so its size costs almost nothing.
#pragma once
#include "net.h"
#pragma push_macro("CLOCK")
#pragma push_macro("WIDTH")
#pragma push_macro("WIDTH2")
#undef CLOCK
#undef WIDTH
#undef WIDTH2
#define CLOCK 2
#ifndef BIGW
#define BIGW 640
#endif
#define WIDTH BIGW
#define WIDTH2 64
namespace big {
#include "net_body.h"
}
#pragma pop_macro("CLOCK")
#pragma pop_macro("WIDTH")
#pragma pop_macro("WIDTH2")
