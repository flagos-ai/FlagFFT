// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#ifndef FLAGFFT_NPU_H
#define FLAGFFT_NPU_H

#include "flagfft.h"

#ifdef __cplusplus
extern "C" {
#endif

// Available in the NPU build. Make the ACL context current, destroy its
// FlagFFT plans, and stop other threads from using FlagFFT in that context.
// Call this before destroying the context, resetting the device, or
// finalizing ACL. Drain waits for in-flight device work and releases cached constants. On success the
// current pool is removed and a later plan can create a new one.
// INVALID_VALUE means the context is missing or ordered allocations are live.
// SETUP_FAILED leaves a closed pool that can be drained again.
flagfftResult flagfftNpuDrainOrderedMemory(void);

#ifdef __cplusplus
}
#endif

#endif
