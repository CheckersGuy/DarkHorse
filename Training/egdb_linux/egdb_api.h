// The egdb driver's API (egdb/egdb.h) for code built on Linux: neutralises the Windows
// calling-convention and DLL keywords of the header.
#pragma once
#ifndef _WIN32
#ifndef __cdecl
#define __cdecl
#endif
#ifndef __declspec
#define __declspec(x)
#endif
#endif
#include "egdb/egdb.h"
