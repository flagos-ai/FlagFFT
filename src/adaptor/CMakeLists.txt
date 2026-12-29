# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

target_sources(flagfft PRIVATE ${CMAKE_CURRENT_LIST_DIR}/context.cpp)

if(BACKEND STREQUAL "NPU")
    find_package(Threads REQUIRED)
    target_sources(flagfft PRIVATE
        ${CMAKE_CURRENT_LIST_DIR}/backend/npu/adaptor.cpp
    )
    target_link_libraries(flagfft PRIVATE Ascend::ascendcl Ascend::runtime Threads::Threads)

elseif(BACKEND STREQUAL "CUDA")
    find_package(CUDAToolkit REQUIRED)
    target_sources(flagfft PRIVATE
        ${CMAKE_CURRENT_LIST_DIR}/backend/cuda/adaptor.cpp
    )
    target_link_libraries(flagfft PRIVATE CUDA::cuda_driver)
elseif(BACKEND STREQUAL "MUSA")
    find_package(Threads REQUIRED)
    target_compile_definitions(flagfft PRIVATE FLAGFFT_MUSA_CONTEXT_EXIT_WORKER=1)
    target_sources(flagfft PRIVATE
        ${CMAKE_CURRENT_LIST_DIR}/backend/musa/adaptor.cpp
    )
    target_link_libraries(flagfft PRIVATE MUSA::musa_runtime Threads::Threads)
elseif(BACKEND STREQUAL "PPU")
    target_sources(flagfft PRIVATE
        ${CMAKE_CURRENT_LIST_DIR}/backend/ppu/adaptor.cpp
    )
    target_link_libraries(flagfft PRIVATE PPU::ppu_runtime)
elseif(BACKEND STREQUAL "IX")
    find_package(CUDAToolkit REQUIRED COMPONENTS cuda_driver)
    target_sources(flagfft PRIVATE
        ${CMAKE_CURRENT_LIST_DIR}/backend/ix/adaptor.cpp
    )
    target_link_libraries(flagfft PRIVATE CUDA::cuda_driver)
elseif(BACKEND STREQUAL "MACA")
    target_sources(flagfft PRIVATE
        ${CMAKE_CURRENT_LIST_DIR}/backend/maca/adaptor.cpp
    )
    target_link_libraries(flagfft PRIVATE MACA::mcruntime)
elseif(BACKEND STREQUAL "HCU")
    target_sources(flagfft PRIVATE
        ${CMAKE_CURRENT_LIST_DIR}/backend/hcu/adaptor.cpp
    )
    target_link_libraries(flagfft PRIVATE hip::host)
else()
    message(FATAL_ERROR "FlagFFT adaptor currently supports only BACKEND=CUDA, BACKEND=MUSA, BACKEND=PPU, BACKEND=IX, BACKEND=MACA, BACKEND=NPU, or BACKEND=HCU")
endif()
