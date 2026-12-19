// force-included first in every file of the egdb_8x8 driver on Linux
#pragma once
#define __declspec(x) EGDB_DECLSPEC_##x
#define EGDB_DECLSPEC_dllexport
#define EGDB_DECLSPEC_dllimport
#define EGDB_DECLSPEC_align(n) __attribute__((aligned(n)))
#define EGDB_DECLSPEC_noinline __attribute__((noinline))
#define __cdecl
#define __forceinline inline __attribute__((always_inline))
#define _stricmp strcasecmp
#define _strnicmp strncasecmp
#define _snprintf snprintf
#define sprintf_s snprintf
#include <cstdarg>
#include <cerrno>
#include <strings.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <cmath>
