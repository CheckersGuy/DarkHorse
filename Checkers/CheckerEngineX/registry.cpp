
#include "registry.h"
#define GC_REGISTRY_NAME "Software\\DarkHorse"

#ifdef DH_TEST_REGISTRY
// Test builds only: settings written by "set" commands are kept in memory and never reach the
// registry (which holds the user's CheckerBoard settings); reads fall back to the registry. The
// export lets a test driver check that it talks to such a build before it sends "set" commands.
#include <cstdio>
#include <map>
#include <mutex>
static std::mutex test_mutex;
static std::map<std::string, int> test_ints;
static std::map<std::string, std::string> test_strings;
extern "C" __declspec(dllexport) int dh_test_registry() { return 1; }
#endif

namespace Registry {

void reg_set_int(const char *name, int val) {
#ifdef DH_TEST_REGISTRY
  std::lock_guard<std::mutex> lock(test_mutex);
  test_ints[name] = val;
  return;
#endif
  HKEY hKey;
  unsigned long result;
  int stat;

  stat = RegCreateKeyEx(HKEY_CURRENT_USER, GC_REGISTRY_NAME, 0, "gc_key", 0,
                        KEY_WRITE, NULL, &hKey, &result);

  stat = RegSetValueEx(hKey, name, 0, REG_DWORD, (LPBYTE)&val, sizeof(DWORD));

  stat = RegCloseKey(hKey);
}

int reg_get_int(const char *name, int *val) {
#ifdef DH_TEST_REGISTRY
  {
    std::lock_guard<std::mutex> lock(test_mutex);
    if (const auto it = test_ints.find(name); it != test_ints.end()) {
      *val = it->second;
      return 0;
    }
  }
#endif
  HKEY hKey;
  unsigned long datatype = REG_DWORD;
  DWORD buffersize = sizeof(DWORD);
  int stat;

  stat = RegOpenKeyEx(HKEY_CURRENT_USER, GC_REGISTRY_NAME, 0, KEY_READ, &hKey);
  if (stat)
    return (stat);

  stat = RegQueryValueEx(hKey, name, 0, &datatype, (LPBYTE)val, &buffersize);

  RegCloseKey(hKey);

  return (stat);
}

void reg_set_string(const char *name, const char *string) {
#ifdef DH_TEST_REGISTRY
  std::lock_guard<std::mutex> lock(test_mutex);
  test_strings[name] = string;
  return;
#endif
  HKEY hKey;
  unsigned long result;
  DWORD stat;

  stat = RegCreateKeyEx(HKEY_CURRENT_USER, GC_REGISTRY_NAME, 0, "gc_key", 0,
                        KEY_WRITE, NULL, &hKey, &result);

  stat = RegSetValueEx(hKey, name, 0, REG_SZ, (LPBYTE)string,
                       (DWORD)(strlen(string) + 1));

  stat = RegCloseKey(hKey);
}

int reg_get_string(const char *name, char *string, int maxlen) {
#ifdef DH_TEST_REGISTRY
  {
    std::lock_guard<std::mutex> lock(test_mutex);
    if (const auto it = test_strings.find(name); it != test_strings.end()) {
      snprintf(string, maxlen, "%s", it->second.c_str());
      return 0;
    }
  }
#endif
  HKEY hKey;
  unsigned long datatype = REG_SZ;
  DWORD buffersize = maxlen;
  int stat;

  /* Open registry key. */
  stat = RegOpenKeyEx(HKEY_CURRENT_USER, GC_REGISTRY_NAME, 0, KEY_READ, &hKey);
  if (stat)
    return (stat);

  stat = RegQueryValueEx(hKey, name, 0, &datatype, (LPBYTE)string, &buffersize);

  /* Close registry key. */
  RegCloseKey(hKey);

  return (stat);
}
void set_enable_wld(bool enable) {
  const auto temp = static_cast<int>(enable);
  reg_set_int("DarkHorse_enable_wld", temp);
}
void set_enable_mtc(bool enable) {
  reg_set_int("DarkHorse_enable_mtc", static_cast<int>(enable));
}
void set_mtc_path(std::string path) {
  reg_set_string("DarkHorse_mtc_path", path.c_str());
}
void set_max_db_pieces(int val) { reg_set_int("DarkHorse_max_db_pieces", val); }
void set_db_size(int val) { reg_set_int("DarkHorse_db_size", val); }
void set_hash_size(int val) { reg_set_int("DarkHorse_hash_size", val); }
void set_threads(int val) { reg_set_int("DarkHorse_threads", val); }
void set_tm(int val) { reg_set_int("DarkHorse_tm", val); }
void set_book_level(int val) { reg_set_int("DarkHorse_book_level", val); }
void set_db_path(std::string path) {
  reg_set_string("DarkHorse_db_path", path.c_str());
}
void set_book_file(std::string path) {
  reg_set_string("DarkHorse_book_file", path.c_str());
}

std::optional<int> get_db_size() {
  int value;
  if (reg_get_int("DarkHorse_db_size", &value) == 0) {
    return std::make_optional(value);
  }
  return std::nullopt;
}

bool use_wld_db() {
  int value;
  if (reg_get_int("DarkHorse_enable_wld", &value) == 0) {
    return value != 0;
  }
  return false;
}

bool use_mtc_db() {
  int value;
  return reg_get_int("DarkHorse_enable_mtc", &value) == 0 && value != 0;
}

std::optional<std::string> get_mtc_path() {
  char data[1024] = {0};
  if (reg_get_string("DarkHorse_mtc_path", data, sizeof data - 1) == 0) {
    return std::make_optional(std::string(data));
  }
  return std::nullopt;
}

std::optional<int> get_hash_size() {
  int value;
  if (reg_get_int("DarkHorse_hash_size", &value) == 0) {
    return std::make_optional(value);
  }
  return std::nullopt;
}

std::optional<int> get_threads() {
  int value;
  if (reg_get_int("DarkHorse_threads", &value) == 0) {
    return std::make_optional(value);
  }
  return std::nullopt;
}

std::optional<int> get_book_level() {
  int value;
  if (reg_get_int("DarkHorse_book_level", &value) == 0) {
    return std::make_optional(value);
  }
  return std::nullopt;
}

std::optional<int> get_tm() {
  int value;
  if (reg_get_int("DarkHorse_tm", &value) == 0) {
    return std::make_optional(value);
  }
  return std::nullopt;
}

std::optional<int> get_max_db_pieces() {
  int value;
  if (reg_get_int("DarkHorse_max_db_pieces", &value) == 0) {
    return std::make_optional(value);
  }
  return std::nullopt;
}
std::optional<std::string> get_db_path() {
  // room for any path CheckerBoard can send ("set dbpath ..." is at most 255 characters)
  char data[1024] = {0};
  if (reg_get_string("DarkHorse_db_path", data, sizeof data - 1) == 0) {
    return std::make_optional(std::string(data));
  }
  return std::nullopt;
}

std::optional<std::string> get_book_file() {
  char data[1024] = {0};
  if (reg_get_string("DarkHorse_book_file", data, sizeof data - 1) == 0) {
    return std::make_optional(std::string(data));
  }
  return std::nullopt;
}

} // namespace Registry
