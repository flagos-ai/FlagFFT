// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include "adaptor/adaptor.h"

#include <atomic>
#include <cstdio>
#include <exception>

#if defined(FLAGFFT_MUSA_CONTEXT_EXIT_WORKER)
#include <thread>
#endif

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

bool run_context_exit_cleanup(void (*cleanup)(void *) noexcept, void *state) noexcept {
#if defined(FLAGFFT_MUSA_CONTEXT_EXIT_WORKER)
  // The runtime's Python bindings may still be tearing down allocator state
  // on the exiting thread. Bind and drain its contexts on a fresh thread.
  try {
    std::jthread worker(cleanup, state);
  } catch (const std::system_error &error) {
    std::fprintf(stderr, "[flagfft] Context exit worker failed: %s\n", error.what());
    return false;
  }
#else
  cleanup(state);
#endif
  return true;
}

}  // namespace flagfft::adaptor

extern "C" flagfftResult flagfftDrainConstantTables() {
  return flagfft::adaptor::drain_current_context();
}
