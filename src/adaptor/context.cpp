// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include "adaptor/adaptor.h"

#include <atomic>
#include <cstdio>
#include <exception>

namespace flagfft::adaptor {
namespace {
constinit std::atomic<ContextDrainHook> drain_hook{nullptr};
}

void register_context_drain_hook(ContextDrainHook hook) noexcept {
  drain_hook.store(hook);
}

flagfftResult drain_current_context() noexcept {
  try {
    const auto hook = drain_hook.load();
    return hook ? hook(current_context_key()) : FLAGFFT_SUCCESS;
  } catch (const std::exception &error) {
    std::fprintf(stderr, "[flagfft] Context drain failed: %s\n", error.what());
    return FLAGFFT_SETUP_FAILED;
  }
}

}  // namespace flagfft::adaptor

extern "C" flagfftResult flagfftDrainConstantTables() {
  return flagfft::adaptor::drain_current_context();
}
