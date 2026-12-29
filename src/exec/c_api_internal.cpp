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

#include "c_api_internal.hpp"

#include "flagfft/base.hpp"


namespace flagfft {

flagfftResult type_metadata(flagfftType type,
                            FlagFFTPrecision &precision,
                            FlagFFTTransformKind &kind,
                            bool &real_input,
                            bool &real_output) {
  switch (type) {
    case FLAGFFT_C2C:
      precision = FlagFFTPrecision::Float32;
      kind = FlagFFTTransformKind::C2C;
      real_input = false;
      real_output = false;
      return FLAGFFT_SUCCESS;
    case FLAGFFT_Z2Z:
      precision = FlagFFTPrecision::Float64;
      kind = FlagFFTTransformKind::Z2Z;
      real_input = false;
      real_output = false;
      return FLAGFFT_SUCCESS;
    case FLAGFFT_R2C:
      precision = FlagFFTPrecision::Float32;
      kind = FlagFFTTransformKind::R2C;
      real_input = true;
      real_output = false;
      return FLAGFFT_SUCCESS;
    case FLAGFFT_D2Z:
      precision = FlagFFTPrecision::Float64;
      kind = FlagFFTTransformKind::D2Z;
      real_input = true;
      real_output = false;
      return FLAGFFT_SUCCESS;
    case FLAGFFT_C2R:
      precision = FlagFFTPrecision::Float32;
      kind = FlagFFTTransformKind::C2R;
      real_input = false;
      real_output = true;
      return FLAGFFT_SUCCESS;
    case FLAGFFT_Z2D:
      precision = FlagFFTPrecision::Float64;
      kind = FlagFFTTransformKind::Z2D;
      real_input = false;
      real_output = true;
      return FLAGFFT_SUCCESS;
  }
  return FLAGFFT_INVALID_TYPE;
}

std::vector<int64_t> copy_dims(const int *values, int rank) {
  std::vector<int64_t> out;
  out.reserve(static_cast<std::size_t>(rank));
  for (int i = 0; i < rank; ++i) {
    out.push_back(static_cast<int64_t>(values[i]));
  }
  return out;
}

FFTRequest request_from_desc(const FlagFFTPlanDesc &desc, std::string direction) {
  FFTRequest request;
  const int64_t logical_size = product(desc.n);
  request.fft_length = desc.rank == 1 ? desc.n[0] : logical_size;
  if (desc.rank == 1) {
    request.input_shape = {desc.batch, desc.n[0]};
    request.input_strides = {desc.idist, desc.istride};
    request.raw_dim = 1;
    request.normalized_dim = 1;
  } else if (desc.rank == 2) {
    request.input_shape = {desc.batch, desc.n[0], desc.n[1]};
    request.input_strides = {desc.idist, desc.n[1] * desc.istride, desc.istride};
    request.raw_dim = 2;
    request.normalized_dim = 2;
  } else {
    request.input_shape = {desc.batch, desc.n[0], desc.n[1], desc.n[2]};
    request.input_strides = {desc.idist,
                             desc.n[1] * desc.n[2] * desc.istride,
                             desc.n[2] * desc.istride,
                             desc.istride};
    request.raw_dim = 3;
    request.normalized_dim = 3;
  }
  request.n = std::nullopt;
  request.requested_n = request.fft_length;
  request.norm = "backward";
  const bool is_double = desc.precision == FlagFFTPrecision::Float64;
  request.input_dtype = is_double ? "complex128" : "complex64";
  request.output_dtype = is_double ? "complex128" : "complex64";
  request.device_type = adaptor::backend_name();
  request.device_index = desc.device_index;
  request.device_arch = desc.device_arch;
  request.input_layout = "contiguous";
  request.requires_contiguous_copy = false;
  request.direction = std::move(direction);
  request.batch = desc.batch;
  return request;
}

FlagFFTPlan *checked_plan(flagfftHandle handle) {
  if (handle == nullptr || handle->impl == nullptr) {
    return nullptr;
  }
  return static_cast<FlagFFTPlan *>(handle->impl);
}

}  // namespace flagfft
