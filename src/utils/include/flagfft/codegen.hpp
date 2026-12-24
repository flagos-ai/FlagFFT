// Copyright 2026 FlagOS Contributors
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#pragma once

#include <atomic>
#include <memory>
#include <mutex>
#include <span>

#include "adaptor/adaptor.h"

namespace flagfft {
using DeviceAllocation = adaptor::Memory;

enum class JitArgKind { DevicePtr, Int32, Int64 };

struct JitKernelArg {
  static JitKernelArg device(adaptor::DevicePtr value);
  static JitKernelArg i32(int32_t value);
  static JitKernelArg i64(int64_t value);

  JitArgKind kind = JitArgKind::DevicePtr;
  adaptor::DevicePtr device_ptr = 0;
  int32_t int32_value = 0;
  int64_t int64_value = 0;
};

struct JitKernel {
  std::string execution_description() const;
  std::string binary_dir;
  ~JitKernel();
  void compile();
  void launch(adaptor::StreamHandle stream,
              const std::vector<JitKernelArg> &kernel_args,
              int64_t grid_x,
              int64_t grid_y,
              int64_t grid_z);
  void launch_args(adaptor::StreamHandle stream, std::span<const JitKernelArg> args,
                   int64_t grid_x, int64_t grid_y, int64_t grid_z);
  void prepare_context_local_launch();

  std::size_t device_workspace_per_program() const;
  void launch_args_with_workspace(adaptor::StreamHandle stream, std::span<const JitKernelArg> args,
                                  int64_t grid_x, int64_t grid_y, int64_t grid_z,
                                  adaptor::DevicePtr workspace);

  std::string kernel_name;
  std::string module_path;
  std::string signature;
  int64_t num_warps = 1;
  int64_t warp_size = 0;
  std::string profile_id;
  int64_t num_stages = 1;
  int64_t batch_per_block = 1;
  int64_t inner_pack = 1;
  std::string npu_join_lowering = "auto";
  bool npu_auto_blockify = false;
  bool npu_single_buffer = false;
  void *jit_function = nullptr;
  std::shared_ptr<void> direct_launch;
  std::shared_ptr<void> context_local_launch;
  std::atomic<bool> compiled{false};
  std::mutex mutex;
};

}  // namespace flagfft
