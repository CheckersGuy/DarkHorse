// Linux glue for the egdb_8x8 driver: the DLL's load-time initialisation, and stubs for
// the database types that are not built here (Cake, Chinook, MTC, 12-piece WLD v3).
#include "egdb.h"
#include "egdb_internal.h"
#include <windows.h>

BOOL APIENTRY DllMain(HANDLE hModule, DWORD ul_reason_for_call, LPVOID lpReserved);
namespace {
struct EgdbInit {
  EgdbInit() { DllMain(nullptr, DLL_PROCESS_ATTACH, nullptr); }
} egdb_init;
}
#define STUB(ns) namespace ns { EGDB_DRIVER *egdb_open(EGDB_BITBOARD_TYPE, int, int, const char *, void (*msg_fn)(const char *), EGDB_TYPE) { msg_fn("this database type is not supported in the Linux build\n"); return 0; } }
STUB(chinook_wld) STUB(kr_mtc) STUB(tun_v3_wld)   // kr_dtw: built (egdb/egdb_dtw.cpp, 2026-12-16)
namespace cake_wld { EGDB_DRIVER *egdb_open(EGDB_BITBOARD_TYPE, int, int, const char *, void (*msg_fn)(const char *)) { msg_fn("Cake databases are not supported in the Linux build\n"); return 0; } }
