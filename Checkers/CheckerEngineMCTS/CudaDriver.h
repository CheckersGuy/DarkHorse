// The CUDA driver API, loaded at run time from the NVIDIA driver itself (libcuda.so.1 / nvcuda.dll). Nothing
// of the CUDA toolkit is needed to build or to run: no headers, no cudart / cuBLAS / cuDNN. The declarations
// below are the stable C ABI of the driver (cuda.h); only what the transformer back end uses.
#ifndef DH_MCTS_CUDADRIVER_H
#define DH_MCTS_CUDADRIVER_H

#include <cstddef>
#include <string>

namespace cuda {

using Result = int; // CUresult, 0 = CUDA_SUCCESS
using Device = int;
using DevicePtr = unsigned long long;
using Context = struct CUctx_st *;
using Module = struct CUmod_st *;
using Function = struct CUfunc_st *;
using Stream = struct CUstream_st *;
using Event = struct CUevent_st *;
using Graph = struct CUgraph_st *;
using GraphExec = struct CUgraphExec_st *;

enum : int {
  ATTR_MAX_SHARED_MEMORY_PER_BLOCK = 8,
  ATTR_MULTIPROCESSOR_COUNT = 16,
  ATTR_COMPUTE_CAPABILITY_MAJOR = 75,
  ATTR_COMPUTE_CAPABILITY_MINOR = 76,
  ATTR_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN = 97,
  FUNC_ATTR_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8,
  JIT_INFO_LOG_BUFFER = 3,
  JIT_INFO_LOG_BUFFER_SIZE_BYTES = 4,
  JIT_ERROR_LOG_BUFFER = 5,
  JIT_ERROR_LOG_BUFFER_SIZE_BYTES = 6,
  JIT_OPTIMIZATION_LEVEL = 7,
  MEMHOSTALLOC_DEVICEMAP = 2,
  STREAM_NON_BLOCKING = 1,
  STREAM_CAPTURE_MODE_THREAD_LOCAL = 1,
  STREAM_CAPTURE_MODE_RELAXED = 2,
};

#if defined(_WIN32)
#define DH_CUDA_CALL __stdcall
#else
#define DH_CUDA_CALL
#endif

// name, return type, parameters
#define DH_CUDA_FUNCTIONS(X)                                                                                         \
  X(cuInit, (unsigned int flags))                                                                                    \
  X(cuDriverGetVersion, (int *version))                                                                              \
  X(cuGetErrorName, (Result error, const char **text))                                                               \
  X(cuGetErrorString, (Result error, const char **text))                                                             \
  X(cuDeviceGet, (Device * device, int ordinal))                                                                     \
  X(cuDeviceGetName, (char *name, int length, Device device))                                                        \
  X(cuDeviceGetAttribute, (int *value, int attribute, Device device))                                                \
  X(cuDeviceTotalMem_v2, (size_t * bytes, Device device))                                                            \
  X(cuDevicePrimaryCtxRetain, (Context * context, Device device))                                                    \
  X(cuDevicePrimaryCtxRelease_v2, (Device device))                                                                   \
  X(cuCtxSetCurrent, (Context context))                                                                              \
  X(cuCtxGetCurrent, (Context * context))                                                                            \
  X(cuCtxSynchronize, ())                                                                                            \
  X(cuModuleLoadDataEx, (Module * module, const void *image, unsigned int options, int *names, void **values))       \
  X(cuModuleGetFunction, (Function * function, Module module, const char *name))                                     \
  X(cuModuleUnload, (Module module))                                                                                 \
  X(cuFuncSetAttribute, (Function function, int attribute, int value))                                               \
  X(cuMemAlloc_v2, (DevicePtr * pointer, size_t bytes))                                                              \
  X(cuMemFree_v2, (DevicePtr pointer))                                                                               \
  X(cuMemAllocHost_v2, (void **pointer, size_t bytes))                                                               \
  X(cuMemHostAlloc, (void **pointer, size_t bytes, unsigned int flags))                                              \
  X(cuMemHostGetDevicePointer_v2, (DevicePtr * pointer, void *host, unsigned int flags))                             \
  X(cuMemFreeHost, (void *pointer))                                                                                  \
  X(cuMemcpyHtoD_v2, (DevicePtr to, const void *from, size_t bytes))                                                 \
  X(cuMemcpyDtoH_v2, (void *to, DevicePtr from, size_t bytes))                                                       \
  X(cuMemcpyHtoDAsync_v2, (DevicePtr to, const void *from, size_t bytes, Stream stream))                             \
  X(cuMemcpyDtoHAsync_v2, (void *to, DevicePtr from, size_t bytes, Stream stream))                                   \
  X(cuMemsetD8Async, (DevicePtr to, unsigned char value, size_t count, Stream stream))                               \
  X(cuStreamCreate, (Stream * stream, unsigned int flags))                                                           \
  X(cuStreamDestroy_v2, (Stream stream))                                                                             \
  X(cuStreamSynchronize, (Stream stream))                                                                            \
  X(cuStreamSetAttribute, (Stream stream, int attribute, const void *value))                                         \
  X(cuCtxSetLimit, (int limit, size_t value))                                                                       \
  X(cuLaunchKernel,                                                                                                  \
    (Function function, unsigned int grid_x, unsigned int grid_y, unsigned int grid_z, unsigned int block_x,         \
     unsigned int block_y, unsigned int block_z, unsigned int shared_bytes, Stream stream, void **parameters,        \
     void **extra))                                                                                                  \
  X(cuEventCreate, (Event * event, unsigned int flags))                                                              \
  X(cuEventRecord, (Event event, Stream stream))                                                                     \
  X(cuEventSynchronize, (Event event))                                                                               \
  X(cuEventElapsedTime, (float *milliseconds, Event start, Event end))                                               \
  X(cuEventDestroy_v2, (Event event))                                                                                \
  X(cuStreamBeginCapture_v2, (Stream stream, int mode))                                                              \
  X(cuStreamEndCapture, (Stream stream, Graph *graph))                                                               \
  X(cuGraphInstantiateWithFlags, (GraphExec * exec, Graph graph, unsigned long long flags))                          \
  X(cuGraphLaunch, (GraphExec exec, Stream stream))                                                                  \
  X(cuGraphExecDestroy, (GraphExec exec))                                                                            \
  X(cuGraphDestroy, (Graph graph))

struct Driver {
#define DH_CUDA_DECLARE(name, parameters) Result(DH_CUDA_CALL *name) parameters = nullptr;
  DH_CUDA_FUNCTIONS(DH_CUDA_DECLARE)
#undef DH_CUDA_DECLARE

  // The process-wide driver: loads the library and resolves every function at the first call.
  // nullptr (and *error) if there is no NVIDIA driver or it lacks a function.
  static const Driver *get(std::string *error = nullptr);
  std::string error_text(Result result) const; // "CUDA_ERROR_OUT_OF_MEMORY (out of memory)"
};

} // namespace cuda

#endif
