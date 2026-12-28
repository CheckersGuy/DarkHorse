#ifndef CHECKERSTEST_MOVELISTE_H
#define CHECKERSTEST_MOVELISTE_H

#include "Line.h"
#include "Move.h"
#include "Position.h"
#include "types.h"
#include <array>

struct Local {
  Move previous, previous_own;
};

class MoveListe {

private:
  int moveCounter = 0;

public:
  // Only the first moveCounter entries are valid; the storage is left uninitialised (a move
  // list is built at every node, zeroing its 768 bytes cost time). Iterate with begin()/end()
  // or up to length().
  union {
    Move liste[MAX_MOVES];
  };

  MoveListe() {}

  int length() const;

  void add_move(Move next);

  template <typename Oracle>
  void sort(Position current, Depth depth, Ply ply, Move ttMove,
            int start_index, Oracle func);

  // sorts the moves from start_index on by descending score (stable), scores move along
  void sort_by(int *scores, int start_index);

  bool is_empty() const;

  const Move &operator[](int index) const;

  Move &operator[](int index);

  void reset();

  void move_to_front(int start_index, Move move);

  template <typename Oracle> void move_to_front(int start_index, Oracle func);

  auto begin() { return &liste[0]; }

  auto end() { return &liste[0] + moveCounter; }

  MoveListe &operator=(const MoveListe &other);

  template <MoveType type> inline void visit(uint32_t &maske, uint32_t &next) {
    add_move(Move{maske, next});
  };

  template <MoveType type>
  inline void visit(uint32_t &from, uint32_t &to, uint32_t &captures) {
    if constexpr (type == KingCapture) {
      // a king can take the same pieces and land on the same square along different paths
      // (around a square in either direction): that is one move, listed once. Two such paths
      // need at least 4 captured pieces (checked on 3M random positions: 4-7)
      if (Bits::pop_count(captures) >= 4)
        for (int i = 0; i < moveCounter; ++i)
          if (liste[i].to == to && liste[i].captures == captures && liste[i].from == from)
            return;
    }
    add_move(Move{from, to, captures});
  };
};

inline bool MoveListe::is_empty() const { return this->moveCounter == 0; }

inline const Move &MoveListe::operator[](int index) const {
  return liste[index];
}

inline Move &MoveListe::operator[](int index) { return liste[index]; }

inline void MoveListe::add_move(Move next) {
  liste[this->moveCounter++] = next;
}

inline int MoveListe::length() const { return moveCounter; }

template <typename Oracle>
void MoveListe::sort(Position current, Depth depth, Ply ply, Move ttMove,
                     int start_index, Oracle oracle) {

  if (moveCounter - start_index <= 1)
    return;
  std::array<int, MAX_MOVES> scores;

  for (auto i = start_index; i < moveCounter; ++i) {
    Move m = liste[i];
    scores[i] = oracle(m);
  }
  sort_by(scores.data(), start_index);
}

inline void MoveListe::sort_by(int *scores, int start_index) {
  for (int i = start_index + 1; i < moveCounter; ++i) {
    const int tmp = scores[i];
    Move tmpMove = liste[i];
    int j;
    for (j = i; j > (start_index) && scores[j - 1] < tmp; --j) {
      liste[j] = liste[j - 1];
      scores[j] = scores[j - 1];
    }
    liste[j] = tmpMove;
    scores[j] = tmp;
  }
}

template <typename Oracle>
void MoveListe::move_to_front(int start_index, Oracle func) {
  // finds the best move according to our oracle and swaps it to the front

  int max_score = -10000;
  int max_index = start_index;
  for (auto i = start_index; i < moveCounter; ++i) {
    const auto score = func(liste[i]);
    if (score > max_score) {
      max_score = score;
      max_index = i;
    }
  }

  const Move temp = liste[start_index];
  liste[start_index] = liste[max_index];
  liste[max_index] = temp;
}

#endif // CHECKERSTEST_MOVELISTE_H
