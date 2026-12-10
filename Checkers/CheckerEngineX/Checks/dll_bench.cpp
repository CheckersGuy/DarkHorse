// dll_bench DLL [depth]: loads a CheckerBoard engine DLL and runs its bench (dh_bench). The node
// count must equal MainEngine --bench of the same version. Also the workload of the DLLs' PGO
// profile run (CMakeLists.txt): an instrumented DLL writes its profile when it is unloaded.
#include <windows.h>
#include <cstdio>
#include <cstdlib>

typedef int (*BENCH)(int depth, char reply[1024]);

int main(int argc, char **argv) {
  if (argc < 2) {
    fprintf(stderr, "usage: dll_bench DLL [depth]\n");
    return 2;
  }
  // the DLL's own folder is searched for its dependencies (egdb64.dll)
  char path[MAX_PATH];
  if (!GetFullPathNameA(argv[1], MAX_PATH, path, nullptr)) {
    fprintf(stderr, "bad path %s\n", argv[1]);
    return 2;
  }
  HMODULE h = LoadLibraryExA(path, nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
  if (!h) {
    fprintf(stderr, "cannot load %s (error %lu)\n", path, GetLastError());
    return 1;
  }
  const auto bench = reinterpret_cast<BENCH>(GetProcAddress(h, "dh_bench"));
  if (!bench) {
    fprintf(stderr, "%s has no dh_bench\n", path);
    FreeLibrary(h);
    return 1;
  }
  char reply[1024] = {0};
  const int ok = bench(argc > 2 ? atoi(argv[2]) : 16, reply);
  printf("%s\n", reply);
  fflush(stdout);
  FreeLibrary(h);
  return ok ? 0 : 1;
}
