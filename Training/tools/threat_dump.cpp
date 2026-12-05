// Reads a POL1 file (positions; children ignored) and prints per position: whether the side to move
// has a capture, and whether the opponent would have one if it were its turn (capture threat).
//   threat_dump FILE.pol1  -> lines "own_jump opp_jump"
#include "Position.h"
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>

int main(int argc, char **argv) {
  std::ifstream in(argv[1], std::ios::binary);
  uint32_t magic = 0;
  uint64_t count = 0;
  in.read(reinterpret_cast<char *>(&magic), 4);
  in.read(reinterpret_cast<char *>(&count), 8);
  for (uint64_t i = 0; i < count; ++i) {
    unsigned char rec[18];
    uint8_t n = 0;
    in.read(reinterpret_cast<char *>(rec), 18);
    in.read(reinterpret_cast<char *>(&n), 1);
    in.ignore(4 * n);
    if (!in)
      break;
    Position pos;
    std::memcpy(&pos.WP, rec, 4);
    std::memcpy(&pos.BP, rec + 4, 4);
    std::memcpy(&pos.K, rec + 8, 4);
    pos.color = static_cast<int8_t>(rec[12]) == -1 ? BLACK : WHITE;
    const bool own = pos.color == BLACK ? pos.has_jumps<BLACK>() : pos.has_jumps<WHITE>();
    const bool opp = pos.color == BLACK ? pos.has_jumps<WHITE>() : pos.has_jumps<BLACK>();
    std::printf("%d %d\n", own, opp);
  }
}
