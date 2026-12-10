#include "Book.h"
#include "MGenerator.h"
#include "MoveListe.h"
#include <algorithm>
#include <cstring>
#include <fstream>

namespace book {

uint64_t fnv1a(const void *data, size_t len, uint64_t h) {
  const auto *p = static_cast<const unsigned char *>(data);
  for (size_t i = 0; i < len; ++i) {
    h ^= p[i];
    h *= 1099511628211ull;
  }
  return h;
}

Entry key_of(const Position &pos) {
  Entry e{};
  e.WP = pos.WP;
  e.BP = pos.BP;
  e.K = pos.K;
  e.color = pos.color == BLACK ? 0 : 1;
  return e;
}

bool write(const std::string &path, std::vector<Entry> entries,
           const std::vector<BookMove> &moves, const Header &settings) {
  std::sort(entries.begin(), entries.end(), key_less);
  Header h = settings;
  std::memcpy(h.magic, MAGIC, sizeof(MAGIC));
  h.entries = entries.size();
  h.moves = moves.size();
  h.checksum = fnv1a(moves.data(), moves.size() * sizeof(BookMove),
                     fnv1a(entries.data(), entries.size() * sizeof(Entry)));
  const std::string tmp = path + ".tmp";
  {
    std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
    if (!out)
      return false;
    out.write(reinterpret_cast<const char *>(&h), sizeof(h));
    out.write(reinterpret_cast<const char *>(entries.data()),
              entries.size() * sizeof(Entry));
    out.write(reinterpret_cast<const char *>(moves.data()),
              moves.size() * sizeof(BookMove));
    if (!out)
      return false;
  }
  return std::rename(tmp.c_str(), path.c_str()) == 0;
}

bool Book::load(const std::string &path, std::string *error) {
  auto fail = [&](const std::string &why) {
    entries.clear();
    moves.clear();
    if (error)
      *error = path + ": " + why;
    return false;
  };
  std::ifstream in(path, std::ios::binary);
  if (!in)
    return fail("cannot open");
  Header h{};
  if (!in.read(reinterpret_cast<char *>(&h), sizeof(h)) ||
      std::memcmp(h.magic, MAGIC, sizeof(MAGIC)) != 0)
    return fail("not a DarkHorse book (.dhbook)");
  if (h.entries > (1ull << 32) || h.moves > (1ull << 34))
    return fail("corrupt header");
  {
    // a corrupt header must not allocate (up to ~100 GB, bad_alloc in the DLL)
    const auto here = in.tellg();
    in.seekg(0, std::ios::end);
    const uint64_t file_size = static_cast<uint64_t>(in.tellg());
    in.seekg(here);
    if (file_size != sizeof(h) + h.entries * sizeof(Entry) + h.moves * sizeof(BookMove))
      return fail("size does not match the header");
  }
  entries.resize(h.entries);
  moves.resize(h.moves);
  if (!in.read(reinterpret_cast<char *>(entries.data()), h.entries * sizeof(Entry)) ||
      !in.read(reinterpret_cast<char *>(moves.data()), h.moves * sizeof(BookMove)))
    return fail("truncated");
  const uint64_t sum = fnv1a(moves.data(), moves.size() * sizeof(BookMove),
                             fnv1a(entries.data(), entries.size() * sizeof(Entry)));
  if (sum != h.checksum)
    return fail("checksum mismatch");
  for (const auto &e : entries)
    if ((uint64_t)e.first + e.n > h.moves)
      return fail("corrupt entry");
  head = h;
  return true;
}

std::vector<std::pair<Move, int>> Book::lookup(const Position &pos) const {
  std::vector<std::pair<Move, int>> out;
  const Entry key = key_of(pos);
  auto it = std::lower_bound(entries.begin(), entries.end(), key, key_less);
  if (it == entries.end() || key_less(key, *it))
    return out;
  Position tmp = pos;
  MoveListe liste;
  get_moves(tmp, liste);
  for (uint32_t i = it->first; i < it->first + it->n; ++i) {
    const BookMove &bm = moves[i];
    for (int k = 0; k < liste.length(); ++k) {
      const Move m = liste[k];
      if (m.get_from_index() == bm.from && m.get_to_index() == bm.to &&
          m.captures == bm.captures) {
        out.emplace_back(m, bm.value);
        break;
      }
    }
  }
  return out;
}

std::vector<Move> Book::candidates(const Position &pos, int level) const {
  std::vector<Move> ok;
  if (level <= 0 || level > 3 || entries.empty())
    return ok;
  const auto cand = lookup(pos);
  if (cand.empty())
    return ok;
  int best = cand.front().second;
  for (const auto &c : cand)
    best = std::max(best, c.second);
  for (const auto &c : cand)
    if (c.second >= best - LEVEL_MARGIN[level])
      ok.push_back(c.first);
  return ok;
}

std::optional<Move> Book::probe(const Position &pos, int level,
                                std::mt19937_64 &rng) const {
  const auto ok = candidates(pos, level);
  if (ok.empty())
    return std::nullopt;
  return ok[std::uniform_int_distribution<size_t>(0, ok.size() - 1)(rng)];
}

} // namespace book
