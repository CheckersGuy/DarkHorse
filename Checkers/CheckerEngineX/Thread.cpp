#include "Thread.h"
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <system_error>
#include <thread>
#include <utility>
#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif

std::vector<std::unique_ptr<ThreadData>> threads = [] {
  std::vector<std::unique_ptr<ThreadData>> v;
  v.emplace_back(std::make_unique<ThreadData>());
  return v;
}();

void set_num_threads(int n) {
  n = std::max(1, n);
  while ((int)threads.size() > n)
    threads.pop_back();
  while ((int)threads.size() < n) {
    threads.emplace_back(std::make_unique<ThreadData>());
    threads.back()->id = (int)threads.size() - 1;
  }
}

int get_num_threads() { return (int)threads.size(); }

ThreadData &main_td() { return *threads[0]; }

uint64_t total_nodes() {
  uint64_t sum = 0;
  for (const auto &t : threads)
    sum += t->nodes.load(std::memory_order_relaxed);
  return sum;
}

namespace {
struct HelperPool {
  std::mutex m;
  std::condition_variable work, done;
  std::function<void(int)> job;
  int next = 1, last = 0; // jobs next..last are waiting for a helper
  int running = 0;        // jobs not finished yet
  int idle = 0;           // helpers without a job (counted from their creation on)
};

// never destroyed: at the end of the process helpers may still wait on it
HelperPool &pool() {
  static HelperPool &p = *new HelperPool;
  return p;
}

void helper_loop() {
  HelperPool &p = pool();
  std::unique_lock<std::mutex> lock(p.m);
  while (p.work.wait_for(lock, std::chrono::seconds(HELPER_IDLE_SECONDS),
                         [&] { return p.next <= p.last; })) {
    const int i = p.next++;
    --p.idle;
    lock.unlock();
    p.job(i); // not replaced before all jobs are finished
    lock.lock();
    ++p.idle;
    if (--p.running == 0)
      p.done.notify_all();
  }
  --p.idle;
}

#if defined(_WIN32)
// A helper holds a reference to its module: CheckerBoard may unload the DLL while helpers are
// waiting. The reference is released as the helper ends.
DWORD WINAPI helper_main(LPVOID module) {
  helper_loop();
  FreeLibraryAndExitThread(static_cast<HMODULE>(module), 0);
  return 0;
}

bool start_helper() {
  HMODULE self = nullptr;
  if (!GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS,
                          reinterpret_cast<LPCSTR>(&helper_main), &self))
    return false;
  if (HANDLE h = CreateThread(nullptr, 0, helper_main, self, 0, nullptr)) {
    CloseHandle(h);
    return true;
  }
  FreeLibrary(self);
  return false;
}
#else
bool start_helper() {
  try {
    std::thread(helper_loop).detach();
    return true;
  } catch (const std::system_error &) {
    return false;
  }
}
#endif
} // namespace

HelperJobs::HelperJobs(int n, std::function<void(int)> job) {
  if (n <= 0)
    return;
  HelperPool &p = pool();
  {
    std::lock_guard<std::mutex> lock(p.m);
    while (p.idle < n && start_helper())
      ++p.idle;
    n = std::min(n, p.idle); // the system gives no more threads: fewer helpers
    p.job = std::move(job);
    p.next = 1;
    p.last = n;
    p.running = n;
  }
  p.work.notify_all();
}

void HelperJobs::wait() {
  HelperPool &p = pool();
  std::unique_lock<std::mutex> lock(p.m);
  p.done.wait(lock, [&] { return p.running == 0; });
}
