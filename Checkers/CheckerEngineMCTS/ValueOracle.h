// Test tool (Linux engines only, switch --oracle): leaf values, and optionally the policy, from external searches
// instead of the net's heads. Worker processes speak MainEngine's rescoring protocol (--eval-loop --no_mlh: first
// line "no_mlh", then one line per FEN line): "score" (mover's view, engine units) = the value label, or with
// --children --children_ft "score n" + n x "from to captures score" = the value label and the score of every
// legal move (the policy labels). So they produce exactly what the heads are trained on: an upper bound for
// what a net imitating such labels perfectly would be worth.
#pragma once

#include "Position.h"

#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <iostream>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

class ValueOracle {
public:
  ValueOracle(const std::string &command, int count) {
    std::signal(SIGPIPE, SIG_IGN);
    for (int i = 0; i < std::max(1, count); ++i) {
      int to[2], from[2];
      if (pipe2(to, O_CLOEXEC) || pipe2(from, O_CLOEXEC))
        fail("pipe");
      const pid_t pid = fork();
      if (pid < 0)
        fail("fork");
      if (pid == 0) {
        dup2(to[0], 0);
        dup2(from[1], 1);
        execl("/bin/sh", "sh", "-c", command.c_str(), static_cast<char *>(nullptr));
        _exit(127);
      }
      close(to[0]);
      close(from[1]);
      workers.push_back({pid, fdopen(to[1], "w"), fdopen(from[0], "r")});
    }
    for (Worker &w : workers) { // ready when the banner has come (the database is open then)
      std::string line;
      do
        line = read_line(w);
      while (line != "no_mlh");
    }
  }
  ~ValueOracle() {
    for (Worker &w : workers) {
      fclose(w.in); // end of input: the worker leaves its loop
      fclose(w.out);
    }
    for (Worker &w : workers)
      waitpid(w.pid, nullptr, 0);
  }
  ValueOracle(const ValueOracle &) = delete;
  ValueOracle &operator=(const ValueOracle &) = delete;

  // out[i] = the worker's numbers for pos[i]: the search value (mover's view), then, if the workers print the
  // moves, their count and "from to captures score" per legal move
  void evaluate(const std::vector<Position> &pos, std::vector<std::vector<int>> &out) {
    const size_t n = pos.size(), k = workers.size();
    out.resize(n);
    for (size_t i = 0; i < n; ++i) {
      const std::string fen = pos[i].get_fen_string() + "\n";
      if (fputs(fen.c_str(), workers[i % k].in) < 0)
        fail("write");
    }
    for (Worker &w : workers)
      if (fflush(w.in))
        fail("write");
    for (size_t i = 0; i < n; ++i) {
      const std::string line = read_line(workers[i % k]);
      out[i].clear();
      const char *at = line.c_str();
      char *end = nullptr;
      for (long v = std::strtol(at, &end, 10); end != at; v = std::strtol(at, &end, 10)) {
        out[i].push_back(static_cast<int>(v));
        at = end;
      }
      if (out[i].empty() || (out[i].size() > 1 && out[i].size() != 2 + 4 * static_cast<size_t>(out[i][1])))
        fail("parse");
    }
    positions += n;
  }

  uint64_t positions = 0;

private:
  struct Worker {
    pid_t pid;
    FILE *in, *out;
  };
  std::vector<Worker> workers;

  [[noreturn]] static void fail(const char *what) {
    std::cerr << "value oracle: " << what << " failed" << std::endl;
    std::exit(1);
  }
  static std::string read_line(Worker &w) {
    char buffer[2048];
    if (!fgets(buffer, sizeof buffer, w.out))
      fail("read (worker gone?)");
    std::string line(buffer);
    while (!line.empty() && (line.back() == '\n' || line.back() == '\r'))
      line.pop_back();
    return line;
  }
};
