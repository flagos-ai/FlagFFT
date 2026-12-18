// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

// Optional LD_PRELOAD companion for a witness build. Use the installed
// driver's declarations so argument types follow the actual SDK.
#include <cerrno>
#include <cstdint>
#include <tuple>

#include <dlfcn.h>
#include <nlohmann/json.hpp>
#include <openssl/sha.h>
#include "runtime/runtime/rt.h"

namespace {
using json = nlohmann::json;

template <class> struct Parameters;
template <class R, class... Args>
struct Parameters<R (*)(Args...)> {
  template <std::size_t I> using Arg = std::tuple_element_t<I, std::tuple<Args...>>;
};

template <class F>
F next(const char *name) {
  const int saved = errno;
  const auto function = reinterpret_cast<F>(dlsym(RTLD_NEXT, name));
  errno = saved;
  return function;
}

bool observing() {
  const int saved = errno;
  using Call = uint64_t (*)();
  const auto call = reinterpret_cast<Call>(dlsym(RTLD_DEFAULT, "flagfft_jit_witness_call"));
  const bool active = call && call() != 0;
  errno = saved;
  return active;
}

template <class Fields>
void record(const char *event, Fields fields) noexcept {
  const int saved = errno;
  try {
    using Record = void (*)(const char *, const char *);
    const auto sink = reinterpret_cast<Record>(dlsym(RTLD_DEFAULT, "flagfft_jit_witness_record"));
    if (sink) sink(event, fields().dump().c_str());
  } catch (...) {
  }
  errno = saved;
}

using Binary = Parameters<decltype(&rtDevBinaryRegister)>;
using Function = Parameters<decltype(&rtFunctionRegister)>;
using Launch = Parameters<decltype(&rtKernelLaunch)>;
}

extern "C" rtError_t rtDevBinaryRegister(Binary::Arg<0> binary, Binary::Arg<1> module) {
  static const auto real = next<decltype(&rtDevBinaryRegister)>("rtDevBinaryRegister");
  if (!real) return static_cast<rtError_t>(-1);
  unsigned char digest[SHA256_DIGEST_LENGTH];
  const int saved = errno;
  const auto length = binary ? binary->length : 0;
  const bool captured = observing() && length &&
      SHA256(static_cast<const unsigned char *>(binary->data), length, digest);
  errno = saved;
  const auto status = real(binary, module);
  if (status == RT_ERROR_NONE && captured) {
    record("driver.binary", [&] {
      constexpr char hex[] = "0123456789abcdef";
      char sha256[2 * SHA256_DIGEST_LENGTH + 1]{};
      for (std::size_t i = 0; i < sizeof(digest); ++i) {
        sha256[2 * i] = hex[digest[i] >> 4];
        sha256[2 * i + 1] = hex[digest[i] & 15];
      }
      return json{{"module", reinterpret_cast<std::uintptr_t>(*module)},
                  {"sha256", sha256}, {"bytes", length}};
    });
  }
  return status;
}

extern "C" rtError_t rtFunctionRegister(Function::Arg<0> module, Function::Arg<1> stub,
                                        Function::Arg<2> name, Function::Arg<3> entry,
                                        Function::Arg<4> mode) {
  static const auto real = next<decltype(&rtFunctionRegister)>("rtFunctionRegister");
  if (!real) return static_cast<rtError_t>(-1);
  const auto status = real(module, stub, name, entry, mode);
  if (status == RT_ERROR_NONE && observing()) {
    record("driver.function", [&] {
      return json{{"module", reinterpret_cast<std::uintptr_t>(module)},
                  {"function", reinterpret_cast<std::uintptr_t>(stub)},
                  {"entry", static_cast<const char *>(entry)}};
    });
  }
  return status;
}

extern "C" rtError_t rtKernelLaunch(Launch::Arg<0> stub, Launch::Arg<1> blocks,
                                    Launch::Arg<2> args, Launch::Arg<3> bytes,
                                    Launch::Arg<4> sm, Launch::Arg<5> stream) {
  static const auto real = next<decltype(&rtKernelLaunch)>("rtKernelLaunch");
  if (!real) return static_cast<rtError_t>(-1);
  const auto status = real(stub, blocks, args, bytes, sm, stream);
  if (status == RT_ERROR_NONE && observing()) {
    record("driver.launch", [&] {
      return json{{"function", reinterpret_cast<std::uintptr_t>(stub)},
                  {"stream", reinterpret_cast<std::uintptr_t>(stream)},
                  {"blocks", blocks}, {"arg_bytes", bytes}};
    });
  }
  return status;
}
