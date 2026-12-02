/**/ //
// Created by Robin on 14.01.2018.
//

#ifndef CHECKERENGINEX_POSITION_H
#define CHECKERENGINEX_POSITION_H

#include "Move.h"
#include "types.h"
#include <optional>
#include <random>
#include <sstream>

// Using the row reversed bitboard layout

const uint32_t temp_mask = 0xf;

inline constexpr uint32_t getHorizontalFlip(uint32_t b) {
  uint32_t x = ((b & MASK_COL_4)) >> 3u;
  x |= (b & MASK_COL_3) >> 1u;
  x |= (b & MASK_COL_1) << 3u;
  x |= (b & MASK_COL_2) << 1u;
  return x;
}

inline constexpr uint32_t getVerticalFlip(uint32_t b) {
  uint32_t x = b >> 28u;
  x |= (b >> 20u) & 0xf0u;
  x |= (b >> 12u) & 0xf00u;
  x |= (b >> 4u) & 0xf000u;

  x |= b << 28u;
  x |= (b << 20u) & 0x0f000000u;
  x |= (b << 12u) & 0x00f00000u;
  x |= (b << 4u) & 0x000f0000u;
  return x;
}

inline constexpr uint32_t getMirrored(uint32_t b) {
  // == getHorizontalFlip(getVerticalFlip(b)), a plain 32-bit reversal
  return Bits::reverse32(b);
}

// Searchstack

struct Position {
  Color color{BLACK};
  uint32_t WP{0u}, BP{0u}, K{0u};

  template <Color color> constexpr uint32_t get_current() const {
    if constexpr (color == BLACK)
      return BP;
    else
      return WP;
  }

  template <Color color, PieceType type> inline uint32_t get_pieces() const {
    if constexpr (color == BLACK && type == KING) {
      return BP & K;
    }
    if constexpr (color == WHITE && type == KING) {
      return WP & K;
    }

    if constexpr (color == BLACK && type == PAWN) {
      return BP & (~K);
    }
    if constexpr (color == WHITE && type == PAWN) {
      return WP & (~K);
    }
  }

  template <Color color> uint32_t get_movers() const {
    const uint32_t nocc = ~(BP | WP);
    const uint32_t current = get_current<color>();
    const uint32_t kings = current & K;

    uint32_t movers =
        (defaultShift<~color>(nocc) | forwardMask<~color>(nocc)) & current;
    if (kings) {
      movers |= (defaultShift<color>(nocc) | forwardMask<color>(nocc)) & kings;
    }
    return movers;
  }

  template <Color color> uint32_t get_attack_squares(uint32_t maske) const {
    const uint32_t nocc = ~(BP | WP);
    const uint32_t current = get_current<color>() & maske;
    const uint32_t kings = current & K;

    uint32_t movers =
        (defaultShift<color>(current) | forwardMask<color>(current));
    movers |= (defaultShift<~color>(kings) | forwardMask<~color>(kings));
    movers &= nocc;
    return movers;
  }

  template <Color color> uint32_t get_jumpers() const {
    const uint32_t nocc = ~(BP | WP);
    const uint32_t current = get_current<color>();
    const uint32_t opp = get_current<~color>();
    const uint32_t kings = current & K;

    uint32_t movers = 0u;
    uint32_t temp = defaultShift<~color>(nocc) & opp;
    if (temp != 0u) {
      movers |= forwardMask<~color>(temp) & current;
    }
    temp = forwardMask<~color>(nocc) & opp;
    if (temp != 0u) {
      movers |= defaultShift<~color>(temp) & current;
    }
    if (kings != 0u) {
      temp = defaultShift<color>(nocc) & opp;
      if (temp != 0u) {
        movers |= forwardMask<color>(temp) & kings;
      }
      temp = forwardMask<color>(nocc) & opp;

      if (temp != 0u) {
        movers |= defaultShift<color>(temp) & kings;
      }
    }
    return movers;
  }

  template <Color color> bool creates_shot(uint32_t from, uint32_t to) const {
    constexpr Color opp_color = ~color;
    const uint32_t moved = from | to; // from,to are disjoint

    const uint32_t own_after = get_current<color>() ^ moved;
    const uint32_t nocc_after = (~(BP | WP)) ^ moved;
    const uint32_t opp = get_current<opp_color>(); // unaffected by our move
    const uint32_t opp_kings = opp & K;            // unaffected by our move

    uint32_t temp = defaultShift<color>(nocc_after) & own_after;
    if (temp && (forwardMask<color>(temp) & opp))
      return true;

    temp = forwardMask<color>(nocc_after) & own_after;
    if (temp && (defaultShift<color>(temp) & opp))
      return true;

    if (opp_kings) {
      temp = defaultShift<opp_color>(nocc_after) & own_after;
      if (temp && (forwardMask<opp_color>(temp) & opp_kings))
        return true;

      temp = forwardMask<opp_color>(nocc_after) & own_after;
      if (temp && (defaultShift<opp_color>(temp) & opp_kings))
        return true;
    }
    return false;
  }

  std::string get_fen_string() const;

  Color get_color() const;

  int piece_count() const;

  template <Color color> bool has_jumps() const {
    return get_jumpers<color>() != 0;
  }

  bool has_jumps(Color color) const;

  bool has_jumps() const;

  bool is_wipe() const;

  bool has_threat() const;

  bool is_empty() const;

  bool is_end() const;

  bool is_legal() const;

  bool has_any_move() const;

  void make_move(Move move);

  void make_move(uint32_t from_index, uint32_t to_index);

  void print_position() const;

  std::string get_pos_string() const;

  // inline: called for every evaluation (black perspective of all nets)
  Position get_color_flip() const {
    Position next;
    next.BP = getMirrored(WP);
    next.WP = getMirrored(BP);
    next.K = getMirrored(K);
    next.color = ~color;
    return next;
  }

  uint32_t get_correction_index() const;

  static Position get_start_position();

  static Position pos_from_fen(std::string fen_string);

  inline bool operator==(const Position &pos) const {
    return (pos.BP == BP && pos.WP == WP && pos.K == K && pos.color == color);
  }

  inline bool operator!=(const Position &other) const {
    return !(*this == other);
  }

  friend std::ostream &operator<<(std::ostream &stream, const Position &pos);

  friend std::istream &operator>>(std::istream &stream, Position &pos);

  // given two consecutive positions,returns the move made
  static std::optional<Move> get_move(Position orig, Position next);

  int bucket_index();

  // Bucket schemes of the networks, identified by a scheme ID (chosen at compile time per
  // net, DH_VALUE_BUCKETS / DH_POLICY_BUCKETS in GameLogic.h); the ID is the bucket count
  // except for the two 256-bucket schemes (bucket_count). "own" = the side to move.
  // Training: Experimental.bucket_ids (must match).
  //   1  (A) no buckets
  //   128 (B) occupancy of squares 7,10,11,14,15,18,19 by the opponent (side to move = white)
  //   12 (C) piece count: <=5,6,7,8,9,10,11,12,13,14-15,16-17,>=18
  //   32 (D) 8 piece bands (<=6,7,8,9,10,11-12,13-15,>=16) x kings: none/own/opponent/both
  //   36 (E) the 12 bands of C x material (men 1, kings 2): behind/equal/ahead
  //   2561 (F, 256) B + 128 if <= 12 pieces
  //   2562 (G, 256) B + 128 if any king on the board
  //   512 (I) B + 128 x piece band (>=18: 0, 13-17: 1, 9-12: 2, <=8: 3)
  static constexpr int bucket_count(int scheme) {
    return scheme == 2561 || scheme == 2562 ? 256 : scheme;
  }
  template <int NUM_BUCKETS> int bucket_index() {
    static_assert(NUM_BUCKETS == 1 || NUM_BUCKETS == 12 || NUM_BUCKETS == 32 ||
                      NUM_BUCKETS == 36 || NUM_BUCKETS == 128 || NUM_BUCKETS == 2561 ||
                      NUM_BUCKETS == 2562 || NUM_BUCKETS == 512,
                  "unknown bucket scheme");
    if constexpr (NUM_BUCKETS == 1) {
      return 0;
    } else if constexpr (NUM_BUCKETS == 12) {
      return piece_count_to_bucket12[piece_count()];
    } else if constexpr (NUM_BUCKETS == 32) {
      const uint32_t own = color == BLACK ? BP : WP, opp = color == BLACK ? WP : BP;
      const int kings = ((own & K) ? 1 : 0) + ((opp & K) ? 2 : 0);
      return piece_count_to_band8[piece_count()] * 4 + kings;
    } else if constexpr (NUM_BUCKETS == 36) {
      const uint32_t own = color == BLACK ? BP : WP, opp = color == BLACK ? WP : BP;
      const int m = (int)Bits::pop_count(own) + (int)Bits::pop_count(own & K) -
                    (int)Bits::pop_count(opp) - (int)Bits::pop_count(opp & K);
      return piece_count_to_bucket12[piece_count()] * 3 + (m < 0 ? 0 : m == 0 ? 1 : 2);
    }

    Position copy = *this;
    if (color == BLACK) {
      copy = copy.get_color_flip();
    }

    const uint32_t maske =
        1 << 6 | 1 << 9 | 1 << 10 | 1 << 13 | 1 << 14 | 1 << 17 | 1 << 18;
    const int central = (int)Bits::pext(copy.BP, maske);
    if constexpr (NUM_BUCKETS == 2561) {
      return central + (piece_count() <= 12 ? 128 : 0);
    } else if constexpr (NUM_BUCKETS == 2562) {
      return central + ((K & (WP | BP)) ? 128 : 0);
    } else if constexpr (NUM_BUCKETS == 512) {
      const int n = piece_count();
      return central + 128 * (n >= 18 ? 0 : n >= 13 ? 1 : n >= 9 ? 2 : 3);
    }
    return central;
  }
};

template <Color color> inline bool king_mobility_critical(const Position &pos) {
  const uint32_t kings = pos.get_pieces<color, KING>();
  if (!kings)
    return false;
  return Bits::pop_count(pos.get_attack_squares<color>(kings)) <= 1;
}

namespace std {
template <> struct hash<Position> {
  std::array<std::array<uint64_t, 4>, 32> keys;
  uint64_t color_black;
  // should not use the existing zobrist keys

  hash() {
    std::mt19937 generator(23123123ull);
    std::uniform_int_distribution<uint64_t> distrib;
    for (int i = 0; i < 32; ++i) {
      for (int j = 0; j < 4; ++j) {
        const auto value = distrib(generator);
        keys[i][j] = value;
      }
    }
    color_black = distrib(generator);
  }

  uint64_t operator()(const Position &s) const {
    const uint32_t BK = s.K & s.BP;
    const uint32_t WK = s.K & s.WP;
    uint64_t nextKey = 0u;
    uint32_t allPieces = s.BP | s.WP;
    while (allPieces) {
      uint32_t index = Bits::bitscan_foward(allPieces);
      uint32_t maske = 1u << index;
      if ((maske & BK)) {
        nextKey ^= keys[index][BKING];
      } else if ((maske & s.BP)) {
        nextKey ^= keys[index][BPAWN];
      }
      if ((maske & WK)) {
        nextKey ^= keys[index][WKING];
      } else if ((maske & s.WP)) {
        nextKey ^= keys[index][WPAWN];
      }
      allPieces &= allPieces - 1u;
    }
    if (s.color == BLACK) {
      nextKey ^= color_black;
    }
    return nextKey;
  }
};
} // namespace std

#endif // CHECKERENGINEX_POSITION_H
