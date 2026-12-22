// dtw_check WLD_DIR DTW_DIR [FEN_FILE] [verify=1]
// Checks the Kingsrow DTW database with the Linux driver:
//  1. verify: the driver's CRC check of every DTW file (reads all of it)
//  2. on the positions of FEN_FILE (one FEN per line, <= 8 pieces) whose side to move has no capture and that are won
//     or lost (WLD database, positions where either side could capture resolved by search): the distance must be found (DtwProbe: stored value or a small search),
//     and every STORED distance must equal the one computed from the moves one ply later
//        won:  1 + min over the moves into lost positions,  lost: 1 + max over the moves
//     (the children's distances again from DtwProbe: stored, or searched through captures / missing slices).
#include "../DtwProbe.h"
#include <fstream>
#include <iostream>

int main(int argc, char **argv) {
  if (argc < 3) {
    std::cerr << "usage: dtw_check WLD_DIR DTW_DIR [FEN_FILE] [verify=1]\n";
    return 2;
  }
  TableBase tb;
  tb.cache_size = 400;
  if (!tb.load_table_base(argv[1], 8))
    return 1;
  if (!tb.load_aux_base(argv[2], 8, 400) || tb.aux_kind != AuxKind::DTW)
    return 1;
  if (argc >= 5 && std::string(argv[3]) == "trace") {
    // dtw_check WLD DTW trace FEN: the position and each move with result, stored value and searched distance
    DtwProbe p(tb);
    const Position pos = Position::pos_from_fen(argv[4]);
    const TB_RESULT w = p.wld(pos);
    const auto d = (w == TB_RESULT::WIN || w == TB_RESULT::LOSS) ? p.dtw(pos, w) : std::nullopt;
    std::cout << "root wld " << (int)w << " (0 win 1 loss 2 draw 3 unknown) stored " << DtwProbe::raw_dtw(tb, pos)
              << " dtw " << (d ? *d : -1) << "\n";
    MoveListe l;
    Position t = pos;
    get_moves(t, l);
    for (int i = 0; i < l.length(); ++i) {
      Position c = pos;
      c.make_move(l[i]);
      const TB_RESULT r = p.wld(c);
      const auto dc = (r == TB_RESULT::WIN || r == TB_RESULT::LOSS) ? p.dtw(c, r) : std::nullopt;
      std::cout << "  " << c.get_fen_string() << " capture " << l[i].is_capture() << " wld " << (int)r << " probe "
                << (int)tb.probe(c) << " stored " << DtwProbe::raw_dtw(tb, c) << " dtw " << (dc ? *dc : -1)
                << " child has a capture " << c.has_jumps() << "\n";
    }
    return 0;
  }
  const bool verify = argc < 5 || std::string(argv[4]) != "0";
  if (verify) {
    std::cout << "verifying the DTW files (CRC of every file) ..." << std::endl;
    const int errors = tb.aux_handle->verify(tb.aux_handle);
    std::cout << "verify: " << (errors ? "ERRORS FOUND" : "all files ok") << " (" << errors << ")" << std::endl;
    if (errors)
      return 1;
  }
  if (argc < 4)
    return 0;
  DtwProbe probe(tb);
  std::ifstream in(argv[3]);
  std::string fen;
  uint64_t n = 0, decided = 0, stored = 0, found = 0, checked = 0, ok = 0, shown = 0, shown_missing = 0;
  uint64_t hist[8] = {};
  while (std::getline(in, fen)) {
    if (fen.empty())
      continue;
    ++n;
    const Position pos = Position::pos_from_fen(fen);
    if (pos.has_jumps(pos.color))
      continue;
    const TB_RESULT w = probe.wld(pos);
    if (w != TB_RESULT::WIN && w != TB_RESULT::LOSS)
      continue;
    ++decided;
    const auto d = probe.dtw(pos, w);
    if (!d) {
      const int bm = Bits::pop_count(pos.BP & ~pos.K), bk = Bits::pop_count(pos.BP & pos.K);
      const int wm = Bits::pop_count(pos.WP & ~pos.K), wk = Bits::pop_count(pos.WP & pos.K);
      if (shown_missing++ < 8)
        std::cout << "NOT FOUND " << fen << " (" << bm << bk << wm << wk << ", raw " << DtwProbe::raw_dtw(tb, pos)
                  << ")\n";
      continue;
    }
    ++found;
    hist[std::min(7, *d / 20)]++;
    const int raw = DtwProbe::raw_dtw(tb, pos);
    if (raw < 0)
      continue;
    ++stored;
    // the stored value against its moves
    MoveListe liste;
    Position tmp = pos;
    get_moves(tmp, liste);
    int best = w == TB_RESULT::WIN ? 1 << 30 : -1;
    bool complete = true;
    for (int i = 0; i < liste.length(); ++i) {
      Position c = pos;
      c.make_move(liste[i]);
      const TB_RESULT r = probe.wld(c);
      if (r == TB_RESULT::UNKNOWN) {
        complete = false;
        break;
      }
      if (w == TB_RESULT::WIN && r != TB_RESULT::LOSS)
        continue;
      const auto dc = probe.dtw(c, r);
      if (!dc) {
        complete = false;
        break;
      }
      best = w == TB_RESULT::WIN ? std::min(best, *dc + 1) : std::max(best, *dc + 1);
    }
    if (!complete)
      continue;
    ++checked;
    const int direct = w == TB_RESULT::WIN ? 2 * raw + 1 : 2 * raw;
    if (direct == best)
      ++ok;
    else if (shown++ < 10)
      std::cout << "MISMATCH " << fen << " " << (w == TB_RESULT::WIN ? "win" : "loss") << " stored " << direct
                << " from the moves " << best << "\n";
  }
  std::cout << "positions " << n << ", won/lost (side to move without a capture) " << decided << ", distance found "
            << found << ", stored directly " << stored << ", stored ones checked against their moves " << checked
            << ", consistent " << ok << ", search nodes " << probe.nodes << "\n";
  std::cout << "distance in plies, bands of 20:";
  for (int i = 0; i < 8; ++i)
    std::cout << " " << hist[i];
  std::cout << " (last: >= 140)\n";
  return checked == ok && found == decided ? 0 : 1;
}
