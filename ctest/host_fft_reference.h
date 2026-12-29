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

#include <bit>
#include <complex>
#include <initializer_list>
#include <numbers>
#include <type_traits>

#include "flagfft_test.h"

namespace flagfft_test {
namespace host_reference {

template <typename Scalar>
class FourierLine {
 public:
  using Complex = std::complex<Scalar>;

  explicit FourierLine(std::size_t length)
      : length_(length),
        width_(std::has_single_bit(length) ? length : std::bit_ceil(2 * length - 1)),
        roots_(width_ / 2), work_(width_) {
    for (std::size_t j = 0; j < roots_.size(); ++j) {
      roots_[j] = std::polar(Scalar{1}, -2 * std::numbers::pi_v<Scalar> * j / width_);
    }
    if (length_ == width_) return;

    chirp_.resize(length_);
    convolution_.resize(width_);
    for (std::size_t j = 0; j < length_; ++j) {
      const auto phase = (static_cast<std::uint64_t>(j) * j) % (2 * length_);
      chirp_[j] = std::polar(Scalar{1}, -std::numbers::pi_v<Scalar> * phase / length_);
      convolution_[j] = std::conj(chirp_[j]);
      if (j) convolution_[width_ - j] = convolution_[j];
    }
    radix2(convolution_);
  }

  void transform(Complex* first, std::size_t stride, bool inverse) {
    for (std::size_t j = 0; j < length_; ++j) {
      const auto value = first[j * stride];
      work_[j] = inverse ? std::conj(value) : value;
    }
    if (chirp_.empty()) {
      radix2(work_);
    } else {
      std::fill(work_.begin() + length_, work_.end(), Complex{});
      for (std::size_t j = 0; j < length_; ++j) work_[j] *= chirp_[j];
      radix2(work_);
      for (std::size_t j = 0; j < width_; ++j) work_[j] = std::conj(work_[j] * convolution_[j]);
      radix2(work_);
      for (std::size_t j = 0; j < length_; ++j) {
        work_[j] = std::conj(work_[j]) * chirp_[j] / static_cast<Scalar>(width_);
      }
    }
    for (std::size_t j = 0; j < length_; ++j) {
      first[j * stride] = inverse ? std::conj(work_[j]) : work_[j];
    }
  }

 private:
  void radix2(std::vector<Complex>& data) const {
    for (std::size_t i = 1, j = 0; i < width_; ++i) {
      auto bit = width_ / 2;
      while (j & bit) {
        j ^= bit;
        bit /= 2;
      }
      j |= bit;
      if (i < j) std::swap(data[i], data[j]);
    }
    for (std::size_t half = 1; half < width_; half *= 2) {
      const auto step = width_ / (2 * half);
      for (std::size_t i = 0; i < width_; i += 2 * half) {
        for (std::size_t j = 0; j < half; ++j) {
          const auto even = data[i + j];
          const auto odd = data[i + j + half] * roots_[j * step];
          data[i + j] = even + odd;
          data[i + j + half] = even - odd;
        }
      }
    }
  }

  std::size_t length_, width_;
  std::vector<Complex> roots_, work_, chirp_, convolution_;
};

template <typename T>
std::vector<T> fft(const std::vector<T>& input, std::initializer_list<int> shape, int direction) {
  using Component = decltype(T::x);
  using Scalar = std::conditional_t<std::is_same_v<Component, float>, double, long double>;
  std::vector<std::complex<Scalar>> data;
  data.reserve(input.size());
  for (auto value : input) data.emplace_back(value.x, value.y);
  std::size_t stride = 1;
  for (auto axis = std::rbegin(shape); axis != std::rend(shape); ++axis) {
    if (*axis == 1) continue;
    FourierLine<Scalar> plan(*axis);
    const auto pitch = stride * *axis;
    for (std::size_t first = 0; first < data.size(); first += pitch) {
      for (std::size_t offset = 0; offset < stride; ++offset) {
        plan.transform(data.data() + first + offset, stride, direction == FLAGFFT_INVERSE);
      }
    }
    stride = pitch;
  }
  std::vector<T> result;
  result.reserve(data.size());
  for (auto value : data) result.push_back({static_cast<Component>(value.real()),
                                           static_cast<Component>(value.imag())});
  return result;
}

template <typename T, typename Real>
std::vector<T> real_forward(const std::vector<Real>& input, std::initializer_list<int> shape) {
  std::vector<T> complex_input;
  complex_input.reserve(input.size());
  for (auto value : input) complex_input.push_back({value, 0});

  auto full = fft(complex_input, shape, FLAGFFT_FORWARD);
  const std::size_t width = *std::rbegin(shape);
  const auto half = width / 2 + 1;
  std::vector<T> compact;
  compact.reserve(full.size() / width * half);
  for (std::size_t offset = 0; offset < full.size(); offset += width) {
    compact.insert(compact.end(), full.begin() + offset, full.begin() + offset + half);
  }
  return compact;
}

template <typename Real, typename T>
std::vector<Real> real_inverse(const std::vector<T>& input, std::initializer_list<int> shape) {
  const std::size_t width = *std::rbegin(shape);
  const auto half = width / 2 + 1;
  std::size_t rows = 1;
  for (auto axis = std::rbegin(shape) + 1; axis != std::rend(shape); ++axis) rows *= *axis;
  const auto batches = input.size() / (rows * half);
  std::vector<T> full(input.size() / half * width);
  for (std::size_t row = 0; row < rows; ++row) {
    std::size_t remaining = row, reflected = 0, pitch = 1;
    for (auto axis = std::rbegin(shape) + 1; axis != std::rend(shape); ++axis) {
      const auto index = remaining % *axis;
      reflected += ((*axis - index) % *axis) * pitch;
      remaining /= *axis;
      pitch *= *axis;
    }
    for (std::size_t b = 0; b < batches; ++b) {
      auto* dest = full.data() + (b * rows + row) * width;
      std::copy_n(input.data() + (b * rows + row) * half, half, dest);
      const auto* peer = input.data() + (b * rows + reflected) * half;
      for (std::size_t k = half; k < width; ++k) {
        const auto value = peer[width - k];
        dest[k] = {value.x, -value.y};
      }
    }
  }
  const auto time_domain = fft(full, shape, FLAGFFT_INVERSE);
  std::vector<Real> result;
  result.reserve(time_domain.size());
  for (auto value : time_domain) result.push_back(value.x);
  return result;
}

}  // namespace host_reference

template <typename T, typename Input>
void expect_transform_reference(const std::vector<T>& actual, const std::vector<T>& device_reference,
                                const std::vector<Input>& input, std::initializer_list<int> shape,
                                int direction, flagfftType type, int length, int batch,
                                const char* input_family) {
  const int elements = static_cast<int>(actual.size() / batch);
  auto stats = error_stats(actual.data(), device_reference.data(), elements, batch);
  const auto limits = accuracy_limits(type, length);
  if (!stats.finite || stats.rel_l2 > limits.rel_l2 || stats.rel_linf > limits.rel_linf) {
    // Resolve disagreement with an independent, higher-precision host FFT.
    // Keep the same error limits for FlagFFT and log the device reference error.
    const auto expected = [&] {
      if constexpr (std::is_arithmetic_v<T>) {
        return host_reference::real_inverse<T>(input, shape);
      } else if constexpr (std::is_arithmetic_v<Input>) {
        return host_reference::real_forward<T>(input, shape);
      } else {
        return host_reference::fft(input, shape, direction);
      }
    }();
    const auto reference_error = error_stats(device_reference.data(), expected.data(), elements, batch);
    std::cout << "Device reference disagreement, compared with host FFT "
              << accuracy_message(reference_error, limits, type, length, batch, input_family) << '\n';
    stats = error_stats(actual.data(), expected.data(), elements, batch);
  }
  expect_reference_accuracy(stats, type, length, batch, input_family);
}

}  // namespace flagfft_test
