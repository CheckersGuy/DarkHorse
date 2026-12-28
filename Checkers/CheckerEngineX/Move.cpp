//
// Created by robin on 10.10.19.
//
#include "Move.h"
#include "Position.h"
#include <array>
#include <sstream>

bool Move::is_pawn_move(const uint32_t kings) const {
  return (from & kings) == 0;
}

bool Move::is_capture() const { return captures != 0u; }

bool Move::is_empty() const {
  return (from == 0u) && (to == 0u) && (captures == 0u);
}

uint32_t Move::get_from_index() const { return Bits::bitscan_foward(from); }

uint32_t Move::get_to_index() const { return Bits::bitscan_foward(to); }

bool Move::operator==(const Move &other) const {
  return (to == other.to) && (from == other.from) &&
         (captures == other.captures);
}

bool Move::operator!=(const Move &other) const { return !((*this) == other); }

bool Move::is_promotion(const uint32_t kings) const {
  constexpr uint32_t promo_squares = PROMO_SQUARES_BLACK | PROMO_SQUARES_WHITE;
  return (((from & kings) == 0u) && ((to & promo_squares) != 0u));
}

std::ostream &operator<<(std::ostream &stream, Move other) {
  stream << "From: " << other.get_from_index()
         << " To: " << other.get_to_index();
  ;
  return stream;
}

std::string Move::get_move_as_string() const {
  std::ostringstream stream;

  stream << "From: " << get_from_index() << " To: " << get_to_index();
  return stream.str();
}

// direction of a quiet move: 0 / 1 upwards (3 or 5 / 4 squares), 2 / 3 downwards (4 / 3 or 5
// squares). Without branches: the direction is not predictable
static inline int move_direction(uint32_t from_index, uint32_t to_index) {
  const int up = to_index > from_index;
  const int diff = up ? to_index - from_index : from_index - to_index;
  const int four = diff == 4;
  return up ? four : 3 - four;
}

int Move::get_move_encoding() const {
  const uint32_t f = get_from_index();
  return 4 * f + move_direction(f, get_to_index());
}

void MoveEncoding::encode_move(Move move) {
  direction = 0; // must be set for empty moves too: the TT entry's age/flag
                 // bitfields share this word and picked up the garbage bits
  if (move.is_empty()) {
    from_index = 32;
    return;
  }
  from_index = move.get_from_index();
  direction = move_direction(move.get_from_index(), move.get_to_index());
}

MoveEncoding::MoveEncoding(Move m) { encode_move(m); }

// destination of every (direction, from square)
static constexpr auto MOVE_TARGETS = [] {
  std::array<std::array<uint32_t, 32>, 4> t{};
  for (int s = 0; s < 32; ++s) {
    const uint32_t from = 1u << s;
    t[0][s] = ((from & MASK_L3) << 3) | ((from & MASK_L5) << 5);
    t[1][s] = from << 4;
    t[2][s] = from >> 4;
    t[3][s] = ((from & MASK_R3) >> 3) | ((from & MASK_R5) >> 5);
  }
  return t;
}();

Move MoveEncoding::get_move() const {
  if (from_index >= 32) { // no move
    return Move{};
  }
  Move move;
  move.from = 1u << from_index;
  move.to = MOVE_TARGETS[direction][from_index];
  return move;
}

Move Move::from_encoding(int encoding) {
  uint32_t orig = encoding / 4;
  uint32_t dir = encoding % 4;
  MoveEncoding encode;
  encode.from_index = orig;
  encode.direction = dir;
  return encode.get_move();
}


