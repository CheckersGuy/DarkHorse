#include "MGenerator.h"
#include "Move.h"
#include "Position.h"

// Kingsrow endgame database driver: egdb64.dll on Windows, the same driver built
// for Linux otherwise (Training/egdb_linux, same API)
#ifdef _WIN32
#include "egdb.h"
typedef char *EGDB_MSG_ARG;
#else
#include "../../Training/egdb_linux/egdb_api.h"
typedef const char *EGDB_MSG_ARG;
#endif
#include "types.h"
#include <cstdint>
#include <optional>
#include <stdio.h>
#include <string>
#include <unordered_map>

void egdb_message_callback(EGDB_MSG_ARG msg);

struct TableBase {

  int num_pieces = 0;
  EGDB_DRIVER *handle{nullptr};
  EGDB_DRIVER *dtw_handle{nullptr};
  EGDB_DRIVER *mtc_handle{nullptr};
  uint64_t cache_size{2000};
#ifdef CHECKERBOARD
  char *reply;
#endif
  ~TableBase();

  // a WLD database is open (probe() returns UNKNOWN at once otherwise)
  bool loaded() const { return handle != nullptr; }

  // opens the WLD database (closing one that is open); false if there is none at `path`
  // (the engine then runs without a database)
  bool load_table_base(std::string path, int num_pieces);

  void load_dtw_base(std::string path, int num_pieces);

  void load_mtc_base(std::string path, int num_pieces);

  TB_RESULT probe(Position pos);

  std::optional<int> probe_dtw(Position pos);

  std::optional<int> probe_mtc(Position pos);

  // closes every open database
  void close();
};
