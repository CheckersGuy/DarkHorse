#include "Endgame.h"
#include "MGenerator.h"
#include "types.h"
#include <chrono>
#include <optional>

TableBase::~TableBase() {}

namespace {
// the kind of a database (EGDB_TYPE values; 13 / 14 = the 12-piece WLD / MTC formats of the Linux driver): a
// loader refuses a database of the wrong kind, else a DTW database opened as WLD would read distances as results
enum class DbKind { WLD, MTC, DTW, OTHER };
DbKind db_kind(EGDB_TYPE t) {
  switch (static_cast<int>(t)) {
  case 0: case 2: case 3: case 4: case 6: case 7: case 9: case 10: case 13:
    return DbKind::WLD;
  case 1: case 5: case 8: case 14:
    return DbKind::MTC;
  case 11: case 12:
    return DbKind::DTW;
  default:
    return DbKind::OTHER;
  }
}
} // namespace
// change how loading works when num_pieces > max_pieces
// just default to max_pieces in that case !
//

bool TableBase::load_table_base(std::string path, int num_pieces) {
  if (handle) { // a reload replaces the open database (its cache and file handles)
    handle->close(handle);
    handle = nullptr;
  }
  this->num_pieces = 0;

  int max_pieces = 0;
  EGDB_TYPE egdb_type;
  /* Check that db files are present, get db type and size. */
  if (egdb_identify(path.c_str(), &egdb_type, &max_pieces)) {
    printf("No database found at %s\n", path.c_str());
    return false;
  }
  if (db_kind(egdb_type) != DbKind::WLD) {
    printf("The database at %s is not a WLD database (type %d)\n", path.c_str(), static_cast<int>(egdb_type));
    return false;
  }
  num_pieces = std::min(num_pieces, max_pieces);

  handle = egdb_open(EGDB_NORMAL, num_pieces, cache_size, path.c_str(),
                     egdb_message_callback);
  if (!handle) {
    std::cerr << "Error returned from egdb_open()" << std::endl;
    return false;
  }
  this->num_pieces = num_pieces;
  max_side = static_cast<int>(egdb_type) == 13 ? 6 : 5; // 13: 12-piece WLD (WLD_TUN_BINIDX)
  return true;
}

void TableBase::close_aux() {
  if (aux_handle)
    aux_handle->close(aux_handle);
  aux_handle = nullptr;
  aux_kind = AuxKind::NONE;
  aux_pieces = 0;
}

void TableBase::close() {
  if (handle)
    handle->close(handle);
  handle = nullptr;
  num_pieces = 0;
  close_aux();
}

bool TableBase::load_aux_base(std::string path, int num_pieces, int cache_mb) {
  close_aux();
  int max_pieces = 0;
  EGDB_TYPE egdb_type;
  if (egdb_identify(path.c_str(), &egdb_type, &max_pieces)) {
    printf("No MTC or DTW database found at %s\n", path.c_str());
    return false;
  }
  const DbKind kind = db_kind(egdb_type);
  if (kind != DbKind::MTC && kind != DbKind::DTW) {
    printf("The database at %s is not an MTC or DTW database (type %d)\n", path.c_str(), static_cast<int>(egdb_type));
    return false;
  }
  num_pieces = std::min(num_pieces, max_pieces);
  aux_handle = egdb_open(EGDB_NORMAL, num_pieces, cache_mb, path.c_str(), egdb_message_callback);
  if (!aux_handle) {
    std::cerr << "Error returned from egdb_open()" << std::endl;
    return false;
  }
  aux_kind = kind == DbKind::MTC ? AuxKind::MTC : AuxKind::DTW;
  aux_pieces = num_pieces;
  return true;
}

std::string describe_database(const std::string &path, bool aux) {
  int max_pieces = 0;
  EGDB_TYPE egdb_type;
  const DbKind kind = egdb_identify(path.c_str(), &egdb_type, &max_pieces) ? DbKind::OTHER : db_kind(egdb_type);
  const bool fits = aux ? (kind == DbKind::MTC || kind == DbKind::DTW) : kind == DbKind::WLD;
  if (!fits)
    return std::string("No ") + (aux ? "MTC or DTW" : "WLD") + " database found in " + path;
  return std::string(kind == DbKind::MTC ? "MTC" : kind == DbKind::DTW ? "DTW" : "WLD") + " database found for " +
         std::to_string(max_pieces) + " pieces in " + path;
}

TB_RESULT TableBase::probe(Position pos, bool cached_only) {
  // the kingsrow wld database does not have a valid value for any positions
  // where side-to-move can capture the kingsrow database only has valid
  // values for positions with at most 5 pieces on one side (6 in the 12-piece database)

  if (handle == nullptr) {
    return TB_RESULT::UNKNOWN;
  }
  // cheapest test first: most searched positions have too many pieces
  if (pos.piece_count() > num_pieces || Bits::pop_count(pos.BP) > max_side ||
      Bits::pop_count(pos.WP) > max_side || pos.has_jumps()) {
    return TB_RESULT::UNKNOWN;
  }
  if (handle == nullptr) {
    return TB_RESULT::UNKNOWN;
  }

  EGDB_NORMAL_BITBOARD board;
  board.white = pos.WP;
  board.black = pos.BP;
  board.king = pos.K;

  EGDB_BITBOARD normal;
  normal.normal = board;
  auto val = handle->lookup(
      handle, &normal, ((pos.color == BLACK) ? EGDB_BLACK : EGDB_WHITE), cached_only ? 1 : 0);

  if (val == EGDB_UNKNOWN)
    return TB_RESULT::UNKNOWN;

  if (val == EGDB_WIN)
    return TB_RESULT::WIN;

  if (val == EGDB_LOSS)
    return TB_RESULT::LOSS;

  if (val == EGDB_DRAW)
    return TB_RESULT::DRAW;

  return TB_RESULT::UNKNOWN;
}

std::optional<int> TableBase::probe_dtw(Position pos) {
  if (aux_handle == nullptr || aux_kind != AuxKind::DTW || pos.piece_count() > aux_pieces)
    return std::nullopt;
  const TB_RESULT wld = probe(pos);
  if (wld != TB_RESULT::WIN && wld != TB_RESULT::LOSS)
    return std::nullopt;
  EGDB_BITBOARD bb;
  bb.normal.white = pos.WP;
  bb.normal.black = pos.BP;
  bb.normal.king = pos.K;
  const int val = aux_handle->lookup(aux_handle, &bb, (pos.color == BLACK) ? EGDB_BLACK : EGDB_WHITE, 0);
  if (val < 0) // not stored (0 is a distance)
    return std::nullopt;
  return wld == TB_RESULT::WIN ? 2 * val + 1 : 2 * val;
}
