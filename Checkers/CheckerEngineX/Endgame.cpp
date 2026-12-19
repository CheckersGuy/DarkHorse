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
  return true;
}

void TableBase::close() {
  for (EGDB_DRIVER **h : {&handle, &dtw_handle, &mtc_handle})
    if (*h) {
      (*h)->close(*h);
      *h = nullptr;
    }
  num_pieces = 0;
}

void TableBase::load_dtw_base(std::string path, int num_pieces) {
  int i, status, nerrors;
  int max_pieces;

  EGDB_TYPE egdb_type;
  /* Check that db files are present, get db type and size. */

  status = egdb_identify(path.c_str(), &egdb_type, &max_pieces);
  // std::cout << "MAX_PIECES: " << max_pieces << std::endl;

  num_pieces = std::min(num_pieces, max_pieces);

  if (status) {
    printf("No database found at %s\n", path.c_str());
    std::exit(-1);
  }
  if (db_kind(egdb_type) != DbKind::DTW) {
    printf("The database at %s is not a DTW database (type %d)\n", path.c_str(), static_cast<int>(egdb_type));
    std::exit(-1);
  }

  dtw_handle = egdb_open(EGDB_NORMAL, num_pieces, cache_size, path.c_str(),
                         egdb_message_callback);
  if (!dtw_handle) {
    std::cerr << "Error returned from egdb_open()" << std::endl;
    std::exit(-1);
  }
}

void TableBase::load_mtc_base(std::string path, int num_pieces) {
  int i, status, nerrors;
  int max_pieces;

  EGDB_TYPE egdb_type;
  /* Check that db files are present, get db type and size. */

  status = egdb_identify(path.c_str(), &egdb_type, &max_pieces);
  // std::cout << "MAX_PIECES: " << max_pieces << std::endl;

  num_pieces = std::min(num_pieces, max_pieces);

  if (status) {
    printf("No database found at %s\n", path.c_str());
    std::exit(-1);
  }
  if (db_kind(egdb_type) != DbKind::MTC) {
    printf("The database at %s is not an MTC database (type %d)\n", path.c_str(), static_cast<int>(egdb_type));
    std::exit(-1);
  }

  mtc_handle = egdb_open(EGDB_NORMAL, num_pieces, cache_size, path.c_str(),
                         egdb_message_callback);
  std::cout << "Loaded MTC with" << num_pieces << " pieces" << std::endl;
  if (!mtc_handle) {
    std::cerr << "Error returned from egdb_open()" << std::endl;
    std::exit(-1);
  }
}

TB_RESULT TableBase::probe(Position pos) {
  // the kingsrow wld database does not have a valid value for any positions
  // where side-to-move can capture the kingsrow database only has valid
  // values for positions with atmost 5 pieces on one side

  if (handle == nullptr) {
    return TB_RESULT::UNKNOWN;
  }
  // cheapest test first: most searched positions have too many pieces
  if (pos.piece_count() > num_pieces || Bits::pop_count(pos.BP) > 5 ||
      Bits::pop_count(pos.WP) > 5 || pos.has_jumps()) {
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
      handle, &normal, ((pos.color == BLACK) ? EGDB_BLACK : EGDB_WHITE), 0);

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
  if (dtw_handle == nullptr) {
    return std::nullopt;
  }

  if (handle == nullptr) {
    return std::nullopt;
  }

  auto wdl = probe(pos);
  if (wdl != TB_RESULT::WIN && wdl != TB_RESULT::LOSS) {
    return std::nullopt;
  }

  EGDB_NORMAL_BITBOARD board;
  board.white = pos.WP;
  board.black = pos.BP;
  board.king = pos.K;

  EGDB_BITBOARD normal;
  normal.normal = board;
  auto val = dtw_handle->lookup(
      dtw_handle, &normal, ((pos.color == BLACK) ? EGDB_BLACK : EGDB_WHITE), 0);

  if (val > 0) {
    if (wdl == TB_RESULT::WIN) {
      return 2 * val + 1;
    } else {
      return 2 * val;
    }
  }
  return std::nullopt;
}

std::optional<int> TableBase::probe_mtc(Position pos) {

  if (pos.has_jumps() || pos.piece_count() > num_pieces ||
      Bits::pop_count(pos.BP) > 5 || Bits::pop_count(pos.WP) > 5) {
    return std::nullopt;
  }
  if (mtc_handle == nullptr) {
    return std::nullopt;
  }

  EGDB_NORMAL_BITBOARD board;
  board.white = pos.WP;
  board.black = pos.BP;
  board.king = pos.K;

  EGDB_BITBOARD normal;
  normal.normal = board;
  auto val = mtc_handle->lookup(
      mtc_handle, &normal, ((pos.color == BLACK) ? EGDB_BLACK : EGDB_WHITE), 0);

  if (val == MTC_LESS_THAN_THRESHOLD) {
    return 9;
  }

  if (val == MTC_THRESHOLD) {
    return 10;
  }

  if (val == MTC_UNKNOWN || val == MTC_LESS_THAN_THRESHOLD ||
      val == MTC_THRESHOLD) {
    return std::nullopt;
  }

  return val;
}
