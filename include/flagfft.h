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

#ifdef __cplusplus
extern "C" {
#endif

/* Opaque backend stream handle; native backend stream handles are interoperable. */
typedef void *flagfftStream_t;

typedef enum flagfftResult_t {
  FLAGFFT_SUCCESS = 0,
  FLAGFFT_INVALID_PLAN = 1,
  FLAGFFT_ALLOC_FAILED = 2,
  FLAGFFT_INVALID_TYPE = 3,
  FLAGFFT_INVALID_VALUE = 4,
  FLAGFFT_INTERNAL_ERROR = 5,
  FLAGFFT_EXEC_FAILED = 6,
  FLAGFFT_SETUP_FAILED = 7,
  FLAGFFT_INVALID_SIZE = 8,
  FLAGFFT_UNALIGNED_DATA = 9,
  FLAGFFT_INCOMPLETE_PARAMETER_LIST = 10,
  FLAGFFT_INVALID_DEVICE = 11,
  FLAGFFT_PARSE_ERROR = 12,
  FLAGFFT_NO_WORKSPACE = 13,
  FLAGFFT_NOT_SUPPORTED = 14,
} flagfftResult;

typedef enum flagfftType_t {
  FLAGFFT_R2C = 0x2a,
  FLAGFFT_C2R = 0x2c,
  FLAGFFT_C2C = 0x29,
  FLAGFFT_D2Z = 0x6a,
  FLAGFFT_Z2D = 0x6c,
  FLAGFFT_Z2Z = 0x69,
} flagfftType;

#define FLAGFFT_FORWARD (-1)
#define FLAGFFT_INVERSE 1

typedef struct flagfftComplex_t {
  float x;
  float y;
} flagfftComplex;

typedef struct flagfftDoubleComplex_t {
  double x;
  double y;
} flagfftDoubleComplex;

typedef float flagfftReal;
typedef double flagfftDoubleReal;

typedef struct flagfftPlan_t *flagfftHandle;

flagfftResult flagfftPlan1d(flagfftHandle *plan, int nx, flagfftType type, int batch);
flagfftResult flagfftPlan2d(flagfftHandle *plan, int nx, int ny, flagfftType type);
flagfftResult flagfftPlan3d(flagfftHandle *plan, int nx, int ny, int nz, flagfftType type);
flagfftResult flagfftPlanMany(flagfftHandle *plan,
                              int rank,
                              int *n,
                              int *inembed,
                              int istride,
                              int idist,
                              int *onembed,
                              int ostride,
                              int odist,
                              flagfftType type,
                              int batch);

flagfftResult flagfftExecC2C(flagfftHandle plan, flagfftComplex *idata, flagfftComplex *odata, int direction);
flagfftResult flagfftExecZ2Z(flagfftHandle plan,
                             flagfftDoubleComplex *idata,
                             flagfftDoubleComplex *odata,
                             int direction);
flagfftResult flagfftExecR2C(flagfftHandle plan, flagfftReal *idata, flagfftComplex *odata);
flagfftResult flagfftExecD2Z(flagfftHandle plan, flagfftDoubleReal *idata, flagfftDoubleComplex *odata);
flagfftResult flagfftExecC2R(flagfftHandle plan, flagfftComplex *idata, flagfftReal *odata);
flagfftResult flagfftExecZ2D(flagfftHandle plan, flagfftDoubleComplex *idata, flagfftDoubleReal *odata);

flagfftResult flagfftSetStream(flagfftHandle plan, flagfftStream_t stream);
flagfftResult flagfftDestroy(flagfftHandle plan);

// Make the context current, destroy its FlagFFT plans, and stop submitting
// work there before draining. Waits for in-flight work and releases cached V2
// constants. Call before destroying the context or finalizing the runtime.
flagfftResult flagfftDrainConstantTables(void);
const char *flagfftGetPlanDescription(flagfftHandle plan);

#ifdef __cplusplus
}
#endif
