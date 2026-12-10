//
// Created by robin on 9/17/18.
//

#ifndef CHECKERENGINEX_LINE_H
#define CHECKERENGINEX_LINE_H

#include "Move.h"
#include "types.h"
#include <array>
#include <string>

class Line {

private:
  // Only the first `counter` moves are valid. The storage is left uninitialised: the search
  // builds a Line for every searched move, and zeroing its 3 KB each time (Move has default
  // member initialisers) cost several percent of the search time.
  union {
    Move myArray[MAX_PLY];
  };
  int counter{0u};

public:
  Line() {}

  Line(const Line &other);

  int length() const;

  void addMove(const Move &move);

  void concat(const Move &best, const Line &line);

  std::string toString() const;

  std::string toString(int max_length) const;

  Move &getFirstMove();

  void clear();

  bool operator==(const Line &other) const;

  bool operator!=(const Line &other) const;

  Line &operator=(const Line &other);

  const Move &operator[](int index) const;

  Move &operator[](int index);

  auto begin();

  auto end();
};

inline auto Line::begin() { return &myArray[0]; }

inline auto Line::end() { return &myArray[0] + counter; }

std::ostream &operator<<(std::ostream &stream, Line &line);

#endif // CHECKERENGINEX_LINE_H
