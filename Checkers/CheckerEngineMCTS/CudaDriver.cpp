#include "CudaDriver.h"

#include <cstdlib>
#include <mutex>

#if defined(_WIN32)
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace cuda {

namespace {

void *open_library(std::string *error) {
  if (const char *off = std::getenv("DH_TF_NO_DRIVER"); off && *off == '1') { // test: a machine without the driver
    *error = "no NVIDIA driver found (DH_TF_NO_DRIVER=1)";
    return nullptr;
  }
#if defined(_WIN32)
  if (HMODULE lib = LoadLibraryA("nvcuda.dll"))
    return lib;
  *error = "no NVIDIA driver found (nvcuda.dll)";
  return nullptr;
#else
  for (const char *name : {"libcuda.so.1", "libcuda.so", "/usr/lib/wsl/lib/libcuda.so.1"})
    if (void *lib = dlopen(name, RTLD_NOW | RTLD_GLOBAL))
      return lib;
  *error = "no NVIDIA driver found (libcuda.so.1)";
  return nullptr;
#endif
}

void *symbol(void *lib, const char *name) {
#if defined(_WIN32)
  return reinterpret_cast<void *>(GetProcAddress(static_cast<HMODULE>(lib), name));
#else
  return dlsym(lib, name);
#endif
}

} // namespace

const Driver *Driver::get(std::string *error) {
  static Driver driver;
  static std::string failure;
  static bool ok = false;
  static std::once_flag once;
  std::call_once(once, [] {
    void *lib = open_library(&failure);
    if (!lib)
      return;
#define DH_CUDA_RESOLVE(name, parameters)                                                                            \
  driver.name = reinterpret_cast<decltype(driver.name)>(symbol(lib, #name));                                         \
  if (!driver.name && failure.empty())                                                                               \
    failure = "the NVIDIA driver is too old (no " #name ")";
    DH_CUDA_FUNCTIONS(DH_CUDA_RESOLVE)
#undef DH_CUDA_RESOLVE
    ok = failure.empty();
  });
  if (!ok && error)
    *error = failure;
  return ok ? &driver : nullptr;
}

std::string Driver::error_text(Result result) const {
  const char *name = nullptr, *text = nullptr;
  cuGetErrorName(result, &name);
  cuGetErrorString(result, &text);
  return std::string(name ? name : "CUDA error ") + (name ? "" : std::to_string(result)) + " (" +
         (text ? text : "?") + ")";
}

} // namespace cuda
