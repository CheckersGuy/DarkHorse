#pragma once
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

enum class AuxKind { NONE, DTW, MTC };

// one line on the database in a folder, e.g. "MTC database found for 10 pieces in ..." (CheckerBoard's check of
// the folders); aux: the DTW / MTC folder, else the WLD folder
std::string describe_database(const std::string &path, bool aux);

struct TableBase {

  int num_pieces = 0;
  EGDB_DRIVER *handle{nullptr};
  int max_side = 5; // most pieces of one side (WLD): 5 up to the 10-piece database, 6 in the 12-piece one
  // auxiliary database with distances, DTW (to the end of the game) or MTC (to the next conversion); used at the
  // root to win won positions quickly (EndgameRoot.h), the search itself only uses the WLD database
  EGDB_DRIVER *aux_handle{nullptr};
  AuxKind aux_kind = AuxKind::NONE;
  int aux_pieces = 0;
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

  // opens the DTW or MTC database at `path` (closing one that is open); false if there is none.
  // cache_mb: the driver's memory (it takes more if its index needs it)
  bool load_aux_base(std::string path, int num_pieces, int cache_mb = 100);

  void close_aux();

  // few enough pieces, in all and on each side
  bool fits(const Position &pos) const {
    return pos.piece_count() <= num_pieces && Bits::pop_count(pos.WP) <= max_side && Bits::pop_count(pos.BP) <= max_side;
  }
  // cached_only: no disk read, UNKNOWN when the block is not in the driver's cache
  TB_RESULT probe(Position pos, bool cached_only = false);

  // the stored distance to the end of the game in plies (DTW database), if the position has one
  std::optional<int> probe_dtw(Position pos);

  // closes every open database
  void close();
};
