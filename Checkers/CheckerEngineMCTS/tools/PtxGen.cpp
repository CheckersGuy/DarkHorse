// Build tool: compiles the back end's CUDA kernels (tf_kernels.cu) to PTX with NVRTC, the compiler library of
// the CUDA toolkit (also in the pip package nvidia-cuda-nvrtc, e.g. in a PyTorch venv). The PTX text is what the
// engine embeds and hands to the driver; neither the engine nor its users need NVRTC.
//
//   PtxGen [--nvrtc LIBNVRTC] [--arch compute_80] [--global-loads-cg] [-I DIR]... [-D NAME[=VALUE]]... IN.cu OUT.ptx
//
// --global-loads-cg: every plain load from and store to global memory bypasses the SM's L1 cache (ld.global ->
// ld.global.cg, st.global -> st.global.cg). Needed when blocks of one kernel read what other blocks wrote earlier
// in the same kernel: L1 is private to an SM, is not told about the other SMs' stores and may hold back its own.
// It does not reach loads without an address space (plain "ld.<type>", emitted for pointers whose origin the
// compiler cannot see, e.g. read from a table); kernels with such loads need fences (see tf_kernels.cu).
// LIBNVRTC: path of libnvrtc.so.12 / nvrtc64_*.dll (default: environment DH_NVRTC, then the loader's search path).
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#if defined(_WIN32)
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace {

using Program = struct _nvrtcProgram *;

void *open_library(const std::string &path) {
#if defined(_WIN32)
  return LoadLibraryA(path.c_str());
#else
  return dlopen(path.c_str(), RTLD_NOW | RTLD_GLOBAL);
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

int main(int argc, char **argv) {
  std::string nvrtc = std::getenv("DH_NVRTC") ? std::getenv("DH_NVRTC") : "", arch = "compute_80";
  std::vector<std::string> options, files;
  bool loads_cg = false;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--nvrtc" && i + 1 < argc)
      nvrtc = argv[++i];
    else if (a == "--arch" && i + 1 < argc)
      arch = argv[++i];
    else if (a == "--global-loads-cg")
      loads_cg = true;
    else if ((a == "-I" || a == "-D") && i + 1 < argc)
      options.push_back(a + argv[++i]);
    else if (a.rfind("-I", 0) == 0 || a.rfind("-D", 0) == 0)
      options.push_back(a);
    else
      files.push_back(a);
  }
  if (files.size() != 2) {
    std::fprintf(stderr, "usage: PtxGen [--nvrtc LIB] [--arch compute_80] [--global-loads-cg] [-I DIR]... [-D NAME[=VALUE]]... IN.cu OUT.ptx\n");
    return 2;
  }
  void *lib = nullptr;
  if (!nvrtc.empty())
    lib = open_library(nvrtc);
  for (const char *name : {"libnvrtc.so.12", "libnvrtc.so.13", "libnvrtc.so", "nvrtc64_120_0.dll", "nvrtc64_130_0.dll"})
    if (!lib)
      lib = open_library(name);
  if (!lib) {
    std::fprintf(stderr, "PtxGen: cannot load NVRTC (%s); pass --nvrtc PATH or set DH_NVRTC\n",
                 nvrtc.empty() ? "libnvrtc.so.12" : nvrtc.c_str());
    return 1;
  }
  auto create = reinterpret_cast<int (*)(Program *, const char *, const char *, int, const char *const *,
                                         const char *const *)>(symbol(lib, "nvrtcCreateProgram"));
  auto compile = reinterpret_cast<int (*)(Program, int, const char *const *)>(symbol(lib, "nvrtcCompileProgram"));
  auto ptx_size = reinterpret_cast<int (*)(Program, size_t *)>(symbol(lib, "nvrtcGetPTXSize"));
  auto get_ptx = reinterpret_cast<int (*)(Program, char *)>(symbol(lib, "nvrtcGetPTX"));
  auto log_size = reinterpret_cast<int (*)(Program, size_t *)>(symbol(lib, "nvrtcGetProgramLogSize"));
  auto get_log = reinterpret_cast<int (*)(Program, char *)>(symbol(lib, "nvrtcGetProgramLog"));
  auto error_string = reinterpret_cast<const char *(*)(int)>(symbol(lib, "nvrtcGetErrorString"));
  auto version = reinterpret_cast<int (*)(int *, int *)>(symbol(lib, "nvrtcVersion"));
  if (!create || !compile || !ptx_size || !get_ptx || !log_size || !get_log || !error_string || !version) {
    std::fprintf(stderr, "PtxGen: the NVRTC library lacks an expected function\n");
    return 1;
  }
  std::ifstream in(files[0]);
  if (!in) {
    std::fprintf(stderr, "PtxGen: cannot read %s\n", files[0].c_str());
    return 1;
  }
  std::stringstream source;
  source << in.rdbuf();
  const std::string text = source.str();
  options.push_back("--gpu-architecture=" + arch);
  options.push_back("-std=c++17");
  options.push_back("-default-device"); // every function is device code: no __device__ needed on helpers
  std::vector<const char *> raw;
  for (const std::string &o : options)
    raw.push_back(o.c_str());
  Program program = nullptr;
  int result = create(&program, text.c_str(), files[0].c_str(), 0, nullptr, nullptr);
  if (result == 0)
    result = compile(program, static_cast<int>(raw.size()), raw.data());
  size_t length = 0;
  if (program && log_size(program, &length) == 0 && length > 1) {
    std::string log(length, '\0');
    get_log(program, log.data());
    std::fprintf(stderr, "%s\n", log.c_str());
  }
  if (result != 0) {
    std::fprintf(stderr, "PtxGen: %s failed: %s\n", files[0].c_str(), error_string(result));
    return 1;
  }
  if (ptx_size(program, &length) != 0 || length == 0) {
    std::fprintf(stderr, "PtxGen: no PTX\n");
    return 1;
  }
  std::string ptx(length, '\0');
  get_ptx(program, ptx.data());
  while (!ptx.empty() && ptx.back() == '\0')
    ptx.pop_back();
  size_t changed = 0;
  if (loads_cg) {
    for (const std::string plain : {"ld.global.", "st.global."})
      for (size_t at = ptx.find(plain); at != std::string::npos; at = ptx.find(plain, at + plain.size())) {
        const std::string next = ptx.substr(at + plain.size(), 3);
        if (next == "cg." || next == "ca." || next == "cs." || next == "lu." || next == "cv." || next == "nc." ||
            next == "wb." || next == "wt.")
          continue;
        ptx.insert(at + plain.size(), "cg.");
        ++changed;
      }
  }
  std::ofstream out(files[1], std::ios::binary);
  out << ptx;
  if (!out) {
    std::fprintf(stderr, "PtxGen: cannot write %s\n", files[1].c_str());
    return 1;
  }
  int major = 0, minor = 0;
  version(&major, &minor);
  std::printf("PtxGen: %s -> %s (%zu bytes, NVRTC %d.%d, %s", files[0].c_str(), files[1].c_str(), ptx.size(), major,
              minor, arch.c_str());
  if (loads_cg)
    std::printf(", %zu global loads and stores bypass L1", changed);
  std::printf(")\n");
  return 0;
}
