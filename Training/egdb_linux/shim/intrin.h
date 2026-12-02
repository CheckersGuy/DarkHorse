#pragma once
#include <x86intrin.h>
#include <cpuid.h>
#include <cstdint>
inline unsigned char _BitScanForward(unsigned long *idx, uint32_t v) { if (!v) return 0; *idx = __builtin_ctz(v); return 1; }
inline unsigned char _BitScanReverse(unsigned long *idx, uint32_t v) { if (!v) return 0; *idx = 31 - __builtin_clz(v); return 1; }
inline unsigned char _BitScanForward64(unsigned long *idx, uint64_t v) { if (!v) return 0; *idx = __builtin_ctzll(v); return 1; }
inline unsigned char _BitScanReverse64(unsigned long *idx, uint64_t v) { if (!v) return 0; *idx = 63 - __builtin_clzll(v); return 1; }
#define __popcnt __builtin_popcount
#define __popcnt64 __builtin_popcountll
// MSVC: __cpuid(int info[4], int leaf); gcc's <cpuid.h> has a 5-argument macro of that name
inline void egdb_cpuid(int info[4], int leaf) { __cpuid_count(leaf, 0, info[0], info[1], info[2], info[3]); }
#undef __cpuid
#define __cpuid(info, leaf) egdb_cpuid(info, leaf)
inline long _InterlockedExchange(volatile long *target, long value) { return __sync_lock_test_and_set(target, value); }
inline long _InterlockedCompareExchange(volatile long *target, long exch, long comp) { return __sync_val_compare_and_swap(target, comp, exch); }
#define _mm_pause_compat() __builtin_ia32_pause()
#define YieldProcessor() __builtin_ia32_pause()
