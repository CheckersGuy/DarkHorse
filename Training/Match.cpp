
// Created by robin on 7/26/18.
//

#include "Match.h"
#include "egdb_linux/egdb_api.h"

// endgame database for adjudication (opened in Match::start, one for all games)
static EGDB_DRIVER *tb_handle = nullptr;
static std::string tb_messages; // the driver's start-up messages (shown on errors)

int tb_probe(const Position &pos, int max_pieces) {
  if (!tb_handle || pos.piece_count() > max_pieces || pos.BP == 0 || pos.WP == 0)
    return 0;
  // the database has no valid value when either side has a capture
  if (pos.has_jumps(BLACK) || pos.has_jumps(WHITE))
    return 0;
  EGDB_BITBOARD b;
  b.normal.black = pos.BP;
  b.normal.white = pos.WP;
  b.normal.king = pos.K;
  const int v = tb_handle->lookup(tb_handle, &b, pos.color == BLACK ? EGDB_BLACK : EGDB_WHITE, 0);
  return (v == EGDB_WIN || v == EGDB_LOSS || v == EGDB_DRAW) ? v : 0;
}

// a played move for --games_out: "a-b", a multiple capture as its full path "axcxb" (start,
// landing squares, end). "a-b" alone is ambiguous when two jump paths with different captured
// pieces join the same squares; the path is rebuilt from the captured pieces (squares 1..32,
// row r = (n-1)/4, column 2*((n-1)%4) + (r even ? 1 : 0), as Training/scripts/checkers_pdn.py)
static bool capture_path(int sq, int to, uint32_t left, std::vector<int> &path) {
  if (!left)
    return sq == to;
  const int r = (sq - 1) / 4, c = 2 * ((sq - 1) % 4) + (r % 2 == 0 ? 1 : 0);
  auto at = [](int rr, int cc) -> int {
    if (rr < 0 || rr > 7 || cc < 0 || cc > 7 || (rr + cc) % 2 == 0)
      return 0;
    return rr * 4 + cc / 2 + 1;
  };
  const int dirs[4][2] = {{1, 1}, {1, -1}, {-1, 1}, {-1, -1}};
  for (auto &d : dirs) {
    const int mid = at(r + d[0], c + d[1]), dst = at(r + 2 * d[0], c + 2 * d[1]);
    if (!mid || !dst || !(left & (1u << (mid - 1))))
      continue;
    path.push_back(dst);
    if (capture_path(dst, to, left & ~(1u << (mid - 1)), path))
      return true;
    path.pop_back();
  }
  return false;
}

static std::string move_text(Move move) {
  const int from = move.get_from_index() + 1, to = move.get_to_index() + 1;
  std::vector<int> path;
  if (Bits::pop_count(move.captures) > 1 && capture_path(from, to, move.captures, path)) {
    std::string s = std::to_string(from);
    for (int x : path)
      s += "x" + std::to_string(x);
    return s;
  }
  return std::to_string(from) + "-" + std::to_string(to);
}

bool Interface::is_n_fold(int n) {
  if (history.empty())
    return false;

  const Position other = history.back();
  return std::count(history.begin(), history.end(), other) >= n;
}

bool Interface::is_legal_move(Move move) {
  MoveListe liste;
  get_moves(pos, liste);
  Position check_pos = pos;
  check_pos.make_move(move);
  for (auto m : liste) { // the legal moves only (the list's other slots are not initialised)
    Position copy = pos;
    copy.make_move(m);
    if (copy == check_pos)
      return true;
  }
  return false;
}

void Engine::setTime(int time) { time_move = time; }

void Engine::setHashSize(int hash) { hash_size = hash; }

std::string Engine::readPipe() {
  std::string message;
  char c;
  int result;
  do {
    result = read(engineRead, (char *)(&c), sizeof(char));
    if (c == char(0) || c == '\n') {
      break;
    } else {
      message += c;
    }

  } while (result != -1);
  return message;
}

void Engine::writeMessage(const std::string &msg) {
  const std::string ex_message = msg + "\n";
  write(engineWrite, (char *)&ex_message.front(),
        sizeof(char) * ex_message.size());
}

// CheckerBoard's maxtime_for_non_incremental_tc (eygilbert/CheckerBoard,
// CheckerBoard.c): 'remaining' is the bank after crediting this move's level.
static double cb_maxtime(double remaining, double increment) {
  if (remaining < 0.4 * increment)
    return 0.4 * increment;
  if (remaining > increment)
    return increment + (remaining - increment) / 2.5;
  return remaining;
}

Move Engine::search() {
  if (state == State::Game_Ready) {
    if (!waiting_response) {
      int maxtime = time_move;
      if (use_bank) {
        bank_ms += time_move;
        maxtime = std::max(1, (int)std::lround(cb_maxtime(bank_ms, time_move)));
      }
      sent_maxtime = maxtime;
      writeMessage("search");
      writeMessage(std::to_string(maxtime));
      search_start = std::chrono::steady_clock::now();
      waiting_response = true;
    }

    auto answer = readPipe();
    if (answer == "new_move") {
      Move move;
      auto line = readPipe();
      std::vector<uint32_t> squares;
      last_has_score = false;
      while (!line.empty()) {
        if (line == "end_move")
          break;
        if (line.rfind("score ", 0) == 0) {
          last_score = std::stoi(line.substr(6));
          last_has_score = true;
        } else {
          squares.emplace_back(std::stoi(line));
        }
        line = readPipe();
      }
      waiting_response = false;
      const double elapsed_ms =
          std::chrono::duration<double, std::milli>(
              std::chrono::steady_clock::now() - search_start)
              .count();
      if (use_bank)
        bank_ms -= elapsed_ms;
      searches++;
      used_ms_sum += elapsed_ms;
      maxtime_ms_sum += sent_maxtime;
      // an answer always names from and to (an empty Move means "no answer yet" to the caller)
      if (squares.size() < 2 ||
          std::any_of(squares.begin(), squares.end(), [](uint32_t s) { return s > 31; })) {
        std::cout << "Got a malformed move (" << squares.size() << " squares)" << std::endl;
        std::exit(EXIT_FAILURE);
      }
      move.from = 1u << squares[0];
      move.to = 1u << squares[1];
      for (auto i = 2; i < squares.size(); ++i) {
        move.captures |= 1u << squares[i];
      }

      return move;
    }
  }
  return Move{};
}

void Engine::newGame(const Position &pos) {
  if (state == State::Init_Ready) {
    if (!waiting_response) {
      writeMessage("new_game");
      writeMessage(pos.get_fen_string());
    }
    waiting_response = true;
    auto answer = readPipe();
    if (answer == "game_ready") {
      state = State::Game_Ready;
      waiting_response = false;
      bank_ms = 0.0; // CheckerBoard resets the clocks at every game
    }
  }
}

void Engine::update() {
  if (state == State::Update) {
    auto answer = readPipe();
    if (answer == "update_ready") {
      waiting_response = false;
      state = State::Game_Ready;
    }
  }
}

void Engine::initEngine() {
  if (state == State::Idle) {
    if (!waiting_response) {
      if (want_score && !sent_report) {
        writeMessage("report_score"); // no reply; older engines ignore it
        sent_report = true;
      }
      writeMessage("init");
      writeMessage(std::to_string(hash_size));
    }
    waiting_response = true;
    auto answer = readPipe();
    if (answer == "init_ready") {
      state = State::Init_Ready;
      waiting_response = false;
    }
  }
}

bool Interface::draw_rule_fires() const {
  if (adj.count <= 0 || (int)scores.size() < adj.min_ply || pos.piece_count() > adj.max_pieces)
    return false;
  const size_t need = 2 * (size_t)adj.count;
  if (scores.size() < need)
    return false;
  for (size_t i = scores.size() - need; i < scores.size(); ++i)
    if (scores[i] == NO_SCORE || std::abs(scores[i]) > adj.score)
      return false;
  return true;
}

bool Interface::is_terminal_state() {
  MoveListe liste;
  get_moves(pos, liste);
  if (liste.length() == 0)
    return true; // the side to move has lost

  // tablebase: once per position (the main loop polls this function), only until the
  // first database position of the game
  if (tb_pieces > 0 && tb_result < 0 && tb_checked_ply != (int)history.size()) {
    tb_checked_ply = (int)history.size();
    const int v = tb_probe(pos, tb_pieces);
    if (v != 0) {
      // v is for the side to move = engine `first_mover`; result from engine 1's view
      const int mover_result = v == EGDB_WIN ? 2 : v == EGDB_LOSS ? 0 : 1;
      tb_result = first_mover == 0 ? mover_result : 2 - mover_result;
      tb_ply = (int)history.size();
    }
  }
  if (tb_result >= 0 && !tb_shadow)
    return true;

  if (is_n_fold(3) || history.size() >= 600)
    return true;
  if (draw_rule_fires()) {
    if (!adj.shadow)
      return true;
    if (shadow_ply < 0)
      shadow_ply = (int)scores.size();
  }
  return false;
}

void Engine::new_move(Move move) {
  writeMessage("new_move");
  writeMessage(std::to_string(move.get_from_index()));
  writeMessage(std::to_string(move.get_to_index()));
  uint32_t captures = move.captures;
  while (captures) {
    writeMessage(std::to_string(Bits::bitscan_foward(captures)));
    captures &= captures - 1u;
  }
  writeMessage("end_move");
}

void Interface::process() {
  for (auto &engine : engines) {
    engine.initEngine();
    engine.newGame(pos);
    engine.update();
  }
  const int second_mover = (first_mover == 0) ? 1 : 0;
  Move move;
  move = engines[first_mover].search();
  if (move.is_empty())
    return; // no answer yet (search() polls the engine's pipe)

  if (Interface::is_legal_move(move)) {
    moves.emplace_back(move_text(move));
    scores.push_back(engines[first_mover].last_has_score ? engines[first_mover].last_score
                                                         : NO_SCORE);
    pos.make_move(move);
    history.emplace_back(pos);
    engines[second_mover].new_move(move);
    first_mover = second_mover;
  } else {
    std::cout << "Got an illegal move" << std::endl;
    pos.print_position();

    std::exit(EXIT_FAILURE);
  }
}

int Match::getMaxGames() { return maxGames; }

void Match::setMaxGames(int games) { this->maxGames = games; }

void Match::setTime(int time) { this->time = time; }

void Match::setOpeningBook(std::string book) {
  this->openingBook = book;
  load_book();
}

void Match::load_book() {
  std::ifstream stream(openingBook);
  if (!stream.good()) {
    std::cerr << "Could not load the openings from " << openingBook
              << std::endl;
    std::exit(-1);
  }
  positions.clear();
  std::string line;
  while (std::getline(stream, line)) {
    if (!line.empty() && line.back() == '\r')
      line.pop_back();
    if (!line.empty())
      positions.emplace_back(line);
  }
  if (positions.size() < 2) {
    std::cerr << "Opening book " << openingBook << " has too few positions"
              << std::endl;
    std::exit(-1);
  }
}

void Match::set_sprt(double elo0, double elo1, double alpha, double beta) {
  sprt_enabled = true;
  this->elo0 = elo0;
  this->elo1 = elo1;
  this->alpha = alpha;
  this->beta = beta;
}

void Match::print_status(int games) {
  double elo, err;
  penta.elo(elo, err);
  printf("games %-6d W-L-D %d-%d-%d  penta [%llu %llu %llu %llu %llu]  "
         "Elo %+.1f +- %.1f",
         games, wins_one, wins_two, draws, (unsigned long long)penta.n[0],
         (unsigned long long)penta.n[1], (unsigned long long)penta.n[2],
         (unsigned long long)penta.n[3], (unsigned long long)penta.n[4], elo,
         err);
  if (sprt_enabled) {
    printf("  LLR %.2f [%.2f, %.2f]", penta.llr(elo0, elo1),
           Sprt::lower_bound(alpha, beta), Sprt::upper_bound(alpha, beta));
  }
  // shadow draw adjudication: games in which the rule fired / of those really decisive
  if (adj.count > 0 && adj.shadow)
    printf("  adj-shadow %llu/%llu",
           (unsigned long long)(shadow_fired[0] + shadow_fired[1] + shadow_fired[2]),
           (unsigned long long)(shadow_fired[0] + shadow_fired[2]));
  else if (adj.count > 0)
    printf("  adj %llu", (unsigned long long)adj_draws);
  // tablebase adjudication: adjudicated games, or in shadow mode games that reached the
  // database / of those with a real result different from the database value
  if (!tb.path.empty() && tb.shadow) {
    uint64_t all = 0, diff = 0;
    for (int a = 0; a < 3; ++a)
      for (int b = 0; b < 3; ++b) {
        all += tb_shadow_stat[a][b];
        if (a != b)
          diff += tb_shadow_stat[a][b];
      }
    printf("  tb-shadow %llu/%llu", (unsigned long long)all, (unsigned long long)diff);
  } else if (!tb.path.empty())
    printf("  tb %llu", (unsigned long long)tb_games);
  printf("\n");
  fflush(stdout);
}

const std::string &Match::getOpeningBook() { return openingBook; }

void Match::setNumThreads(int threads) { this->threads = threads; }

int Match::getNumThreads() { return threads; }

void Match::setHashSize(int hash) { this->hash_size = hash; }

void Interface::reset_engines() {
  for (auto &engine : engines) {
    engine.state = Engine::State::Idle;
  }
  pos = Position{};
}

void Interface::terminate_engines() {
  for (auto &engine : engines) {
    engine.writeMessage("terminate");
  }
}

std::string Match::get_start_pos(size_t &pos_counter) {
  if (pos_counter >= positions.size() - 1)
    pos_counter = 0u;

  return positions[pos_counter++];
}

void Match::start() {
  // this probably needs to be reworked
  system("echo ' \\e[1;31m Engine Match \\e[0m' ");
  std::cout << "Engine1: " << first << std::endl;
  std::cout << "Engine2: " << second << std::endl;

  const int numEngines = 2;
  const int num_matches = this->threads;

  std::vector<Interface> interfaces;
  std::cout << "OpeningBook: " << openingBook << std::endl;
  std::cout << "Number of Positions: " << positions.size() << std::endl;
  std::vector<std::string> engine_paths{first, second};

  int mainPipe[num_matches][numEngines][2];
  int enginePipe[num_matches][numEngines][2];
  int game_count = -num_matches;

  const size_t num_local = positions.size() / num_matches;
  for (int p = 0; p < num_matches; ++p) {
    Engine engine{first, Engine::State::Idle, enginePipe[p][0][0],
                  mainPipe[p][0][1]};
    engine.setTime(times.first);
    engine.setHashSize(hash_size);
    engine.use_bank = time_bank;
    Engine engine2{second, Engine::State::Idle, enginePipe[p][1][0],
                   mainPipe[p][1][1]};
    engine2.setTime(times.second);
    engine2.setHashSize(hash_size);
    engine2.use_bank = time_bank;
    engine.want_score = engine2.want_score = adj.count > 0;
    interfaces.emplace_back(Interface{engine, engine2});
    interfaces.back().adj = adj;
    interfaces.back().tb_pieces = tb.path.empty() ? 0 : tb.pieces;
    interfaces.back().tb_shadow = tb.shadow;
    interfaces[p].pos_counter = num_local * p;
  }
  if (use_book_seed) {
    std::mt19937_64 book_rng(book_seed);
    for (auto &inter : interfaces)
      inter.pos_counter = book_rng() % (positions.size() - 1);
  }
  auto &first = interfaces.front();
  std::cout << "Time: " << times.first << " " << times.second
            << (time_bank ? " (CheckerBoard time bank)" : " (fixed per move)")
            << std::endl;

  // Every game needs 4 pipes (8 fds) while the engines are started. Many
  // parallel games (cloud machines) exceed the usual soft limit of 1024 open
  // files, so raise it to the hard limit; pipe() failures are fatal below.
  {
    rlimit rl{};
    if (getrlimit(RLIMIT_NOFILE, &rl) == 0 && rl.rlim_cur < rl.rlim_max) {
      rl.rlim_cur = rl.rlim_max;
      setrlimit(RLIMIT_NOFILE, &rl);
    }
    if (getrlimit(RLIMIT_NOFILE, &rl) == 0 &&
        rl.rlim_cur < static_cast<rlim_t>(8 * num_matches + 64)) {
      std::cerr << "open-file limit " << rl.rlim_cur << " is too small for "
                << num_matches << " parallel games (needs about "
                << 8 * num_matches + 64 << "); raise it with ulimit -n"
                << std::endl;
      exit(EXIT_FAILURE);
    }
  }

  std::ofstream games_file;
  if (!games_out.empty()) {
    games_file.open(games_out, std::ios::app);
    std::cout << "Games: " << games_out << std::endl;
  }
  pid_t pid;
  int finished_games = 0;

  int sprt_result = 0; // -1: H0 accepted, 1: H1 accepted
  for (int p = 0; p < num_matches; ++p) {
    for (auto i = 0; i < numEngines; ++i) {
      // O_CLOEXEC: an engine must not inherit the pipes of the other games
      // (dup2 below clears the flag on its own stdin/stdout)
      if (pipe2(mainPipe[p][i], O_CLOEXEC) != 0 ||
          pipe2(enginePipe[p][i], O_CLOEXEC) != 0) {
        perror("pipe");
        exit(EXIT_FAILURE);
      }
      pid = fork();
      if (pid < 0) {
        perror("fork");
        exit(EXIT_FAILURE);
      } else if (pid == 0) {
        dup2(mainPipe[p][i][0], STDIN_FILENO);
        dup2(enginePipe[p][i][1], STDOUT_FILENO);
        const std::string e = "../Training/Engines/" + engine_paths[i];
        const std::string command = "./" + e;
        auto argument = (i == 0) ? arg1 : arg2;
        if (argument.empty()) {

          execlp(command.c_str(), e.c_str(), (char *)NULL);
        } else {

          execlp(command.c_str(), e.c_str(), argument.c_str(), (char *)NULL);
        }
        perror(("exec " + command).c_str());
        _exit(EXIT_FAILURE);
      }
      // parent: close the engine's ends right away (keeps 4 fds per game)
      close(mainPipe[p][i][0]);
      close(enginePipe[p][i][1]);
      fcntl64(enginePipe[p][i][0], F_SETFL, O_NONBLOCK | O_RDONLY);
    }
  }
  if (pid > 0 && !tb.path.empty()) {
    // after the engines were started (they must not inherit the database files)
    tb_handle = egdb_open(EGDB_NORMAL, tb.pieces, tb.cache_mb, tb.path.c_str(),
                          [](const char *m) { tb_messages += m; });
    if (!tb_handle) {
      std::cerr << "Could not open the endgame database in " << tb.path << " for "
                << tb.pieces << " pieces:\n" << tb_messages << std::endl;
      for (auto &inter : interfaces)
        inter.terminate_engines();
      exit(EXIT_FAILURE);
    }
    printf("Tablebase: %s, %d pieces, %d MB cache%s\n", tb.path.c_str(), tb.pieces,
           tb.cache_mb, tb.shadow ? " [shadow]" : " (games end at the first database position)");
    fflush(stdout);
  }
  if (pid > 0) {
    if (sprt_enabled) {
      printf("SPRT: elo0 %.2f elo1 %.2f alpha %.3f beta %.3f (logistic Elo, "
             "pentanomial)\n",
             elo0, elo1, alpha, beta);
    }
    const double llr_lower = Sprt::lower_bound(alpha, beta);
    const double llr_upper = Sprt::upper_bound(alpha, beta);
    while (game_count < maxGames && sprt_result == 0) {
      for (int k = 0; k < interfaces.size(); ++k) {
        Interface &inter = interfaces[k];
        if (inter.pos.is_empty()) {
          if (inter.first_game) {
            inter.first_mover = 0;
            std::string fen_string = get_start_pos(inter.pos_counter);
            // std::cout<<fen_string<<std::endl;
            inter.start_pos = Position::pos_from_fen(fen_string);
            inter.first_game = false;
          } else {
            inter.first_mover = 1;
            inter.first_game = true;
          }
          inter.pos = inter.start_pos;
          inter.game_first_mover = inter.first_mover;
          inter.moves.clear();
          inter.scores.clear();
          inter.shadow_ply = -1;
          inter.tb_result = inter.tb_ply = inter.tb_checked_ply = -1;
        }

        if (inter.is_terminal_state()) {
          game_count++;
          finished_games++;
          MoveListe liste;
          get_moves(inter.pos, liste);
          int result; // engine 1's result in half points
          if (liste.length() == 0) {
            // the side to move has lost
            if (inter.first_mover == 0) {
              wins_two++;
              result = 0;
            } else {
              wins_one++;
              result = 2;
            }
          } else if (inter.tb_result >= 0 && !tb.shadow) {
            // adjudicated by the endgame database (exact value of the position)
            result = inter.tb_result;
            (result == 2 ? wins_one : result == 0 ? wins_two : draws)++;
            tb_games++;
          } else {
            draws++;
            result = 1;
            if (!adj.shadow && inter.draw_rule_fires())
              adj_draws++;
          }
          total_plies += inter.moves.size();
          if (tb.shadow && inter.tb_result >= 0) {
            tb_shadow_stat[inter.tb_result][result]++;
            tb_saved += inter.moves.size() - inter.tb_ply;
          }
          if (adj.shadow && inter.shadow_ply >= 0) {
            shadow_fired[result]++;
            shadow_saved += inter.moves.size() - inter.shadow_ply;
          }

          // first_game is false while the first game of a pair is running
          // and true again once the colour-swapped second game has started
          if (!inter.first_game) {
            inter.pending_result = result;
          } else if (inter.pending_result >= 0) {
            penta.add(inter.pending_result + result);
            inter.pending_result = -1;
            print_status(finished_games);
            if (sprt_enabled) {
              const double llr = penta.llr(elo0, elo1);
              if (llr >= llr_upper)
                sprt_result = 1;
              else if (llr <= llr_lower)
                sprt_result = -1;
            }
          }

          // game record: start FEN; engine that moved first (1/2); moves; result
          // from engine 1's view (1 win, 1/2 draw, 0 loss)
          if (games_file.is_open()) {
            games_file << inter.start_pos.get_fen_string() << ";e"
                       << inter.game_first_mover + 1 << ";";
            for (size_t m = 0; m < inter.moves.size(); ++m)
              games_file << (m ? " " : "") << inter.moves[m];
            games_file << ";" << (result == 2 ? "1" : result == 1 ? "1/2" : "0") << "\n";
            games_file.flush();
          }
          inter.reset_engines();
          inter.history.clear();
          inter.moves.clear();
          continue;
        }
        inter.process();
      }
    }
  }
  for (auto &inter : interfaces) {
    inter.terminate_engines();
  }
  int status;
  for (int p = 0; p < num_matches; ++p) {
    for (int k = 0; k < numEngines; ++k) {
      wait(&status);
    }
  }
  if (pid > 0) {
    for (int e = 0; e < 2; ++e) {
      uint64_t n = 0;
      double used = 0.0, sent = 0.0;
      for (auto &inter : interfaces) {
        n += inter.engines[e].searches;
        used += inter.engines[e].used_ms_sum;
        sent += inter.engines[e].maxtime_ms_sum;
      }
      if (n > 0)
        printf("Engine%d time: %llu moves, avg used %.2f ms, avg maxtime sent "
               "%.2f ms\n",
               e + 1, (unsigned long long)n, used / n, sent / n);
    }
    if (adj.count > 0 && finished_games > 0) {
      printf("Draw adjudication (%d moves each, |score| <= %d, from ply %d, <= %d pieces)%s: ",
             adj.count, adj.score, adj.min_ply, adj.max_pieces, adj.shadow ? " [shadow]" : "");
      if (adj.shadow)
        printf("would have fired in %llu games (real results: %llu draws, %llu decisive), "
               "%.1f %% of all plies saved\n",
               (unsigned long long)(shadow_fired[0] + shadow_fired[1] + shadow_fired[2]),
               (unsigned long long)shadow_fired[1],
               (unsigned long long)(shadow_fired[0] + shadow_fired[2]),
               100.0 * shadow_saved / std::max<uint64_t>(1, total_plies));
      else
        printf("%llu of %d games, avg %.1f plies per game\n", (unsigned long long)adj_draws,
               finished_games, (double)total_plies / finished_games);
    }
    if (!tb.path.empty() && finished_games > 0) {
      if (tb.shadow) {
        const char *names[3] = {"loss", "draw", "win"};
        printf("Tablebase [shadow], database value at the first database position vs the real "
               "result (engine 1's view), %.1f %% of all plies after it:\n",
               100.0 * tb_saved / std::max<uint64_t>(1, total_plies));
        for (int a = 0; a < 3; ++a)
          printf("  database %-4s -> real loss %llu, draw %llu, win %llu\n", names[a],
                 (unsigned long long)tb_shadow_stat[a][0], (unsigned long long)tb_shadow_stat[a][1],
                 (unsigned long long)tb_shadow_stat[a][2]);
      } else {
        printf("Tablebase: %llu of %d games adjudicated, avg %.1f plies per game\n",
               (unsigned long long)tb_games, finished_games, (double)total_plies / finished_games);
      }
    }
    std::cout << "Final: ";
    print_status(finished_games);
    if (sprt_enabled) {
      const double llr = penta.llr(elo0, elo1);
      if (sprt_result == 1)
        printf("SPRT: H1 accepted (elo0=%.2f elo1=%.2f), LLR %.2f\n", elo0,
               elo1, llr);
      else if (sprt_result == -1)
        printf("SPRT: H0 accepted (elo0=%.2f elo1=%.2f), LLR %.2f\n", elo0,
               elo1, llr);
      else
        printf("SPRT: inconclusive after %d games, LLR %.2f\n",
               finished_games, llr);
    }
  }
  std::cout << "Finished the match" << std::endl;
}

void Match::set_arg1(std::string arg) { arg1 = arg; }

void Match::set_arg2(std::string arg) { arg2 = arg; }

void Match::set_time(int time_one, int time_two) {
  times.first = time_one;
  times.second = time_two;
}
