// Opening book (.dhbook): written by Training/BookGen.cpp (drop-out expansion),
// read by MainEngine (--book_file / --book_level) and the CheckerBoard DLL.
// The book is a separate file, never embedded in the binaries.
//
// File layout (little endian):
//   Header  (64 bytes): magic "DHBOOK1\0", entry count, move count, generator
//                       settings (nodes per search, ply cost, units per ply),
//                       FNV-1a checksum of everything after the header
//   Entry[count]       sorted by key (WP, BP, K, color): 20 bytes each
//   BookMove[moves]    the moves of entry i are moves[first .. first + n), best first
#ifndef DARKHORSE_BOOK_H
#define DARKHORSE_BOOK_H

#include "Move.h"
#include "Position.h"
#include <cstdint>
#include <optional>
#include <random>
#include <string>
#include <vector>

namespace book {

#pragma pack(push, 1)
struct Header {
  char magic[8];            // "DHBOOK1\0"
  uint64_t entries;
  uint64_t moves;
  uint64_t nodes;           // node budget of the generator's searches
  double ply_cost;
  double units_per_ply;
  uint64_t checksum;        // FNV-1a over entries + moves
  uint64_t reserved;
};

struct Entry {
  uint32_t WP, BP, K;
  uint8_t color;            // 0 = black to move, 1 = white to move
  uint8_t n;                // number of moves
  uint16_t reserved;
  uint32_t first;           // index of the first move in the move array
};

struct BookMove {
  uint8_t from, to;         // square indices 0..31
  int16_t value;            // from the mover's view (engine units)
  uint32_t captures;        // bitmask of the captured squares
};
#pragma pack(pop)
static_assert(sizeof(Header) == 64 && sizeof(Entry) == 20 && sizeof(BookMove) == 8);

inline constexpr char MAGIC[8] = {'D', 'H', 'B', 'O', 'O', 'K', '1', '\0'};

// margins (engine units below the best book move) of the CheckerBoard book levels
//   1 = all kinds of moves, 2 = good moves, 3 = best moves
inline constexpr int LEVEL_MARGIN[4] = {0, 25, 10, 0};

uint64_t fnv1a(const void *data, size_t len, uint64_t h = 1469598103934665603ull);

inline bool key_less(const Entry &a, const Entry &b) {
  if (a.WP != b.WP) return a.WP < b.WP;
  if (a.BP != b.BP) return a.BP < b.BP;
  if (a.K != b.K) return a.K < b.K;
  return a.color < b.color;
}

Entry key_of(const Position &pos);

// writes a book; entries need not be sorted (moves of each entry best first)
bool write(const std::string &path, std::vector<Entry> entries,
           const std::vector<BookMove> &moves, const Header &settings);

class Book {
public:
  // false (and an empty book) if the file is missing, truncated or corrupt;
  // `error` then says why
  bool load(const std::string &path, std::string *error = nullptr);
  bool loaded() const { return !entries.empty(); }
  size_t size() const { return entries.size(); }
  const Header &header() const { return head; }

  // all book moves of a position (best first), mapped to legal moves; empty if
  // the position is not in the book
  std::vector<std::pair<Move, int>> lookup(const Position &pos) const;

  // the book moves within LEVEL_MARGIN[level] of the best (level 1..3; empty if the
  // position is not in the book or level is 0)
  std::vector<Move> candidates(const Position &pos, int level) const;

  // the move to play at a CheckerBoard book level (1..3; 0 = none): a random move
  // among the candidates
  std::optional<Move> probe(const Position &pos, int level, std::mt19937_64 &rng) const;

private:
  Header head{};
  std::vector<Entry> entries;
  std::vector<BookMove> moves;
};

} // namespace book

#endif // DARKHORSE_BOOK_H
