#ifndef REGISTRY
#define REGISTRY

#include "windows.h"
#include <iostream>
#include <optional>
#include <string>
namespace Registry {

constexpr inline int REG_MSG_SIZE = 100;

void reg_set_int(const char *name, int val);
int reg_get_int(const char *name, int *val);

void reg_set_string(const char *name, const char *string);
int reg_get_string(const char *name, char *string, int maxlen);

void set_db_size(int val);
void set_hash_size(int val);
void set_threads(int val);
void set_tm(int val);
void set_book_level(int val);
void set_db_path(std::string path);
void set_book_file(std::string path);
void set_enable_wld(bool enable);
void set_max_db_pieces(int val);
void set_enable_mtc(bool enable);
void set_mtc_path(std::string path);
std::optional<int> get_db_size();
std::optional<int> get_hash_size();
std::optional<int> get_threads();
std::optional<int> get_tm();
std::optional<int> get_book_level();
std::optional<std::string> get_db_path();
std::optional<std::string> get_book_file();
std::optional<int> get_max_db_pieces();
bool use_wld_db();
std::optional<std::string> get_mtc_path();
bool use_mtc_db();

} // namespace Registry
#endif
