// Minimal Windows API shim for building Ed Gilbert's egdb_8x8 driver on Linux.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

typedef int BOOL;
typedef uint32_t DWORD;
typedef unsigned long SIZE_T;
typedef const char *LPCSTR;
typedef void *LPVOID;
#define __int64 long   // 64 bits on Linux, the same type as int64_t
typedef void *HANDLE;
union LARGE_INTEGER {
  struct { uint32_t LowPart; int32_t HighPart; };
  long long QuadPart;
};
#define __cdecl
#define TRUE 1
#define FALSE 0
#define INVALID_HANDLE_VALUE ((HANDLE)(intptr_t)-1)
#define GENERIC_READ 1
#define FILE_SHARE_READ 1
#define OPEN_EXISTING 3
#define FILE_BEGIN SEEK_SET
#define FILE_FLAG_NO_BUFFERING 0
#define FILE_FLAG_RANDOM_ACCESS 0
#define FILE_FLAG_SEQUENTIAL_SCAN 0
#define FILE_ATTRIBUTE_NORMAL 0
#define FILE_ATTRIBUTE_DIRECTORY 0x10
#define MEM_COMMIT 0x1000
#define MEM_RESERVE 0x2000
#define MEM_RELEASE 0x8000
#define PAGE_READWRITE 4
#define MAX_PATH 260

inline int egdb_fd(HANDLE h) { return (int)(intptr_t)h - 1; }   // handle = fd + 1 (0 stays "null")
inline HANDLE CreateFile(const char *name, DWORD, DWORD, void *, DWORD, DWORD, void *) {
  int fd = open(name, O_RDONLY);
  return fd < 0 ? INVALID_HANDLE_VALUE : (HANDLE)(intptr_t)(fd + 1);
}
#define CreateFileA CreateFile
inline BOOL CloseHandle(HANDLE h) { return close(egdb_fd(h)) == 0; }
inline BOOL ReadFile(HANDLE h, void *buf, DWORD n, DWORD *got, void *) {
  ssize_t total = 0;
  while ((size_t)total < n) {
    ssize_t r = read(egdb_fd(h), (char *)buf + total, n - total);
    if (r < 0) { *got = (DWORD)total; return FALSE; }
    if (r == 0) break;
    total += r;
  }
  *got = (DWORD)total;
  return TRUE;
}
inline BOOL SetFilePointerEx(HANDLE h, LARGE_INTEGER pos, LARGE_INTEGER *newpos, DWORD whence) {
  off_t r = lseek(egdb_fd(h), (off_t)pos.QuadPart, (int)whence);
  if (r == (off_t)-1) return FALSE;
  if (newpos) newpos->QuadPart = r;
  return TRUE;
}
inline DWORD SetFilePointer(HANDLE h, long dist, long *high, DWORD whence) {
  off_t off = dist;
  if (high) off |= ((off_t)*high) << 32;
  off_t r = lseek(egdb_fd(h), off, (int)whence);
  return r == (off_t)-1 ? (DWORD)-1 : (DWORD)r;
}
inline BOOL GetFileSizeEx(HANDLE h, LARGE_INTEGER *size) {
  struct stat st;
  if (fstat(egdb_fd(h), &st) != 0) return FALSE;
  size->QuadPart = st.st_size;
  return TRUE;
}
inline DWORD GetLastError() { return (DWORD)errno; }
inline void *VirtualAlloc(void *, size_t size, DWORD, DWORD) {
  void *p = mmap(nullptr, size + 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (p == MAP_FAILED) return nullptr;
  *(size_t *)p = size + 4096;        // remember the size for VirtualFree
  return (char *)p + 4096;
}
inline BOOL VirtualFree(void *p, size_t, DWORD) {
  if (!p) return TRUE;
  char *base = (char *)p - 4096;
  return munmap(base, *(size_t *)base) == 0;
}
inline void Sleep(DWORD ms) { usleep(ms * 1000); }
inline DWORD GetTickCount() {
  timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
  return (DWORD)(ts.tv_sec * 1000 + ts.tv_nsec / 1000000);
}
struct WIN32_FIND_DATA { DWORD dwFileAttributes; };
inline HANDLE FindFirstFile(const char *name, WIN32_FIND_DATA *d) {
  struct stat st;
  if (stat(name, &st) != 0) return INVALID_HANDLE_VALUE;
  d->dwFileAttributes = S_ISDIR(st.st_mode) ? FILE_ATTRIBUTE_DIRECTORY : 0;
  return (HANDLE)(intptr_t)1;
}
inline BOOL FindClose(HANDLE) { return TRUE; }

#define APIENTRY
#define WINAPI
#define DLL_PROCESS_ATTACH 1
#define DLL_THREAD_ATTACH 2
#define DLL_THREAD_DETACH 3
#define DLL_PROCESS_DETACH 0
inline DWORD GetFileSize(HANDLE h, DWORD *high) {
  struct stat st;
  if (fstat(egdb_fd(h), &st) != 0) return (DWORD)-1;
  if (high) *high = (DWORD)((uint64_t)st.st_size >> 32);
  return (DWORD)st.st_size;
}
struct MEMORYSTATUS { size_t dwAvailPhys, dwTotalPhys; };
inline void GlobalMemoryStatus(MEMORYSTATUS *m) {
  m->dwAvailPhys = (size_t)sysconf(_SC_AVPHYS_PAGES) * (size_t)sysconf(_SC_PAGESIZE);
  m->dwTotalPhys = (size_t)sysconf(_SC_PHYS_PAGES) * (size_t)sysconf(_SC_PAGESIZE);
}
struct SYSTEM_INFO { DWORD dwPageSize, dwNumberOfProcessors, dwAllocationGranularity; };
inline void GetSystemInfo(SYSTEM_INFO *s) {
  s->dwPageSize = (DWORD)sysconf(_SC_PAGESIZE);
  s->dwNumberOfProcessors = (DWORD)sysconf(_SC_NPROCESSORS_ONLN);
  s->dwAllocationGranularity = 65536;
}

typedef uint32_t UINT32;
typedef uint64_t UINT64;
typedef int32_t INT32;
typedef int64_t INT64;
typedef unsigned int UINT;
inline BOOL QueryPerformanceFrequency(LARGE_INTEGER *f) { f->QuadPart = 1000000000LL; return TRUE; }
inline BOOL QueryPerformanceCounter(LARGE_INTEGER *c) {
  timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
  c->QuadPart = (long long)ts.tv_sec * 1000000000LL + ts.tv_nsec;
  return TRUE;
}
#define FILE_ATTRIBUTE_READONLY 1
