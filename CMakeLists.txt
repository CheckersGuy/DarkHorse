cmake_minimum_required(VERSION 3.9)
project(reading)
SET(CMAKE_CXX_STANDARD 20)
SET(CMAKE_BUILD_TYPE "Release")

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_INTERPROCEDURAL_OPTIMIZATION_RELEASE ON)
  add_compile_options("-march=x86-64-v3")
  add_compile_options("-O3")

add_link_options(
    -static-libstdc++
    -static-libgcc
)
include_directories("${CMAKE_CURRENT_SOURCE_DIR}/Checkers/CheckerEngineX")

# Lazy SMP search threads (Windows targets link winpthread explicitly below)
if (UNIX)
  find_package(Threads REQUIRED)
  link_libraries(Threads::Threads)
endif()

# Kingsrow endgame database driver (Ed Gilbert's egdb_8x8, built for Linux, see
# Training/egdb_linux/README.md): the engine's tablebase code (Endgame.cpp, MainEngine
# --tb_path) and tablebase adjudication in Train --match. Linked into every target.
if (UNIX)
  set(EGDB_LINUX ${CMAKE_CURRENT_SOURCE_DIR}/Training/egdb_linux)
  file(GLOB EGDB_LINUX_SRC ${EGDB_LINUX}/egdb/*.cpp ${EGDB_LINUX}/engine/*.cpp ${EGDB_LINUX}/builddb/*.cpp)
  add_library(egdb_linux STATIC ${EGDB_LINUX_SRC} ${EGDB_LINUX}/linux_glue.cpp)
  target_include_directories(egdb_linux BEFORE PRIVATE ${EGDB_LINUX}/shim ${EGDB_LINUX}/egdb ${EGDB_LINUX}/engine ${EGDB_LINUX}/builddb)
  target_compile_options(egdb_linux PRIVATE -fpermissive -w -include ${EGDB_LINUX}/shim/compat.h)
  target_compile_definitions(egdb_linux PRIVATE EGDB_EXPORTS)
  set_target_properties(egdb_linux PROPERTIES POSITION_INDEPENDENT_CODE ON)
  link_libraries(egdb_linux)
endif()


if (UNIX)
    include_directories(${CMAKE_CURRENT_SOURCE_DIR}/Training)
    file(GLOB THeaders ${CMAKE_CURRENT_SOURCE_DIR}/Training/*.h)
    file(GLOB TSources ${CMAKE_CURRENT_SOURCE_DIR}/Training/*.cpp ${CMAKE_CURRENT_SOURCE_DIR}/Training/*.cc)
    file(GLOB PySources ${CMAKE_CURRENT_SOURCE_DIR}/Checkers/CheckerEngineX/Position.cpp)
    file(GLOB PyHeaders ${CMAKE_CURRENT_SOURCE_DIR}/Checkers/CheckerEngineX/Position.h)
    list(REMOVE_ITEM TSources  ${CMAKE_CURRENT_SOURCE_DIR}/Checkers/CheckerEngineX/CheckerBoard.cpp)
    list(REMOVE_ITEM THeaders ${CMAKE_CURRENT_SOURCE_DIR}/Checkers/CheckerEngineX/CheckerBoard.h)
    list(REMOVE_ITEM THeaders ${CMAKE_CURRENT_SOURCE_DIR}/Training/egdb.h)
endif ()


file(GLOB CHeaders ${CMAKE_CURRENT_SOURCE_DIR}/Checkers/CheckerEngineX/*.h)
file(GLOB CSources ${CMAKE_CURRENT_SOURCE_DIR}/Checkers/CheckerEngineX/*.cpp)

if (UNIX)
  list(REMOVE_ITEM CHeaders ${CMAKE_CURRENT_SOURCE_DIR}/Checkers/CheckerEngineX/helper.h)
  list(REMOVE_ITEM CSources ${CMAKE_CURRENT_SOURCE_DIR}/Checkers/CheckerEngineX/helper.cpp)
  list(REMOVE_ITEM CHeaders ${CMAKE_CURRENT_SOURCE_DIR}/Checkers/CheckerEngineX/registry.h)
  list(REMOVE_ITEM CSources ${CMAKE_CURRENT_SOURCE_DIR}/Checkers/CheckerEngineX/registry.cpp)
endif()


list(REMOVE_ITEM CHeaders "${CMAKE_CURRENT_SOURCE_DIR}/Checkers/CheckerEngineX/CheckerBoard.h")
list(REMOVE_ITEM CSources "${CMAKE_CURRENT_SOURCE_DIR}/Checkers/CheckerEngineX/CheckerBoard.cpp")

if(UNIX)
list(REMOVE_ITEM CHeaders "${CMAKE_CURRENT_SOURCE_DIR}/Checkers/CheckerEngineX/egdb.h")
list(REMOVE_ITEM CHeaders "${CMAKE_CURRENT_SOURCE_DIR}/Checkers/CheckerEngineX/egd64.lib")
endif()

list(REMOVE_ITEM CSources "${CMAKE_CURRENT_SOURCE_DIR}/Checkers/CheckerEngineX/test.cpp")
list(REMOVE_ITEM CSources "${CMAKE_CURRENT_SOURCE_DIR}/Checkers/CheckerEngineX/main.cpp")
list(REMOVE_ITEM CSources "${CMAKE_CURRENT_SOURCE_DIR}/Checkers/CheckerEngineX/netpack_tool.cpp")
list(REMOVE_ITEM TSources ${CMAKE_CURRENT_SOURCE_DIR}/Training/test.cpp)
list(REMOVE_ITEM TSources ${CMAKE_CURRENT_SOURCE_DIR}/Training/main.cpp)
list(REMOVE_ITEM TSources ${CMAKE_CURRENT_SOURCE_DIR}/Training/permutation.cpp)
list(REMOVE_ITEM TSources ${CMAKE_CURRENT_SOURCE_DIR}/Training/rescorer.cpp)
list(REMOVE_ITEM TSources ${CMAKE_CURRENT_SOURCE_DIR}/Training/BookGen.cpp)



add_executable(MainEngine ${CMAKE_CURRENT_SOURCE_DIR}/Checkers/CheckerEngineX/main.cpp ${CHeaders} ${CSources})
# VNNI variant: identical to MainEngine (x86-64-v3 / AVX2) plus AVX-VNNI, so the int8
# dot products of the nets use vpdpbusd (Simd.h). Runs on Intel Core 12th gen+ and
# AMD Zen 5; the binary checks the CPU at startup. Bit-exact with the AVX2 build.
set(VNNI_FLAGS "-mavxvnni")
add_executable(MainEngine-vnni ${CMAKE_CURRENT_SOURCE_DIR}/Checkers/CheckerEngineX/main.cpp ${CHeaders} ${CSources})
target_compile_options(MainEngine-vnni PRIVATE ${VNNI_FLAGS})
target_compile_definitions(MainEngine-vnni PUBLIC "USEDB")
# AVX-512 variant: MainEngine-vnni plus 512-bit accumulator update and activation
# (AMD Zen 4+ with AVX-VNNI = Zen 5, Intel with AVX-512 + AVX-VNNI). Bit-exact.
set(AVX512_FLAGS -mavx512f -mavx512bw -mavx512vl -mavx512dq -mavx512vnni)
add_executable(MainEngine-avx512 ${CMAKE_CURRENT_SOURCE_DIR}/Checkers/CheckerEngineX/main.cpp ${CHeaders} ${CSources})
target_compile_options(MainEngine-avx512 PRIVATE ${AVX512_FLAGS})
target_compile_definitions(MainEngine-avx512 PUBLIC "USEDB")
set_target_properties(MainEngine-avx512 PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/cmake-build-debug")
# Bucket-scheme experiments (compile time, see Position::bucket_index): AVX-512 builds
# whose value net (-vbN) or policy net (-pbN) has N buckets: 1 (none), 12 (piece count),
# 32 (piece bands x kings), 36 (piece count x material); scheme IDs 2561 (F: B x phase,
# 256 buckets), 2562 (G: B x kings on the board, 256), 512 (I: B x 4 piece bands). They need --value_file /
# --policy_file with a net of that scheme (the embedded nets have 128 buckets).
# Value-net width experiments: MainEngine-avx512-vlN with a value net N wide (accumulator half,
# default 2048); they need --value_file with a net of that width (train_value.py --l1 N).
foreach(l1 1024 1536 4096)
  set(tgt MainEngine-avx512-vl${l1})
  add_executable(${tgt} ${CMAKE_CURRENT_SOURCE_DIR}/Checkers/CheckerEngineX/main.cpp ${CHeaders} ${CSources})
  target_compile_options(${tgt} PRIVATE ${AVX512_FLAGS})
  target_compile_definitions(${tgt} PUBLIC "USEDB" "DH_VALUE_L1=${l1}" "DH_VALUE_RES=0")
  set_target_properties(${tgt} PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/cmake-build-debug")
endforeach()
# Dual-activation build: MainEngine-avx512-dual (value net trained with --dual-act, needs --value_file;
# kept for the 4B net, owner 2026-12-03)
add_executable(MainEngine-avx512-dual ${CMAKE_CURRENT_SOURCE_DIR}/Checkers/CheckerEngineX/main.cpp ${CHeaders} ${CSources})
target_compile_options(MainEngine-avx512-dual PRIVATE ${AVX512_FLAGS})
target_compile_definitions(MainEngine-avx512-dual PUBLIC "USEDB" "DH_VALUE_DUAL=1" "DH_VALUE_RES=0")
set_target_properties(MainEngine-avx512-dual PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/cmake-build-debug")
# Plain value-net build: MainEngine-avx512-plain (hidden layers without the residual stack, the
# architecture of the nets before 2026-12-06, e.g. value2048_1B40.quant; needs --value_file)
add_executable(MainEngine-avx512-plain ${CMAKE_CURRENT_SOURCE_DIR}/Checkers/CheckerEngineX/main.cpp ${CHeaders} ${CSources})
target_compile_options(MainEngine-avx512-plain PRIVATE ${AVX512_FLAGS})
target_compile_definitions(MainEngine-avx512-plain PUBLIC "USEDB" "DH_VALUE_RES=0")
set_target_properties(MainEngine-avx512-plain PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/cmake-build-debug")
# Residual-stack build: MainEngine-avx512-res (value net trained with --residual, needs --value_file)
add_executable(MainEngine-avx512-res ${CMAKE_CURRENT_SOURCE_DIR}/Checkers/CheckerEngineX/main.cpp ${CHeaders} ${CSources})
target_compile_options(MainEngine-avx512-res PRIVATE ${AVX512_FLAGS})
target_compile_definitions(MainEngine-avx512-res PUBLIC "USEDB" "DH_VALUE_RES=128")
set_target_properties(MainEngine-avx512-res PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/cmake-build-debug")
# MainEngine-avx512-pres8: policy net with the 8-bucket residual stack (train_policy.py --residual
# --res-buckets 8; needs --policy_file); -res8-pres8: both nets residual (value --value_file too)
add_executable(MainEngine-avx512-pres8 ${CMAKE_CURRENT_SOURCE_DIR}/Checkers/CheckerEngineX/main.cpp ${CHeaders} ${CSources})
target_compile_options(MainEngine-avx512-pres8 PRIVATE ${AVX512_FLAGS})
target_compile_definitions(MainEngine-avx512-pres8 PUBLIC "USEDB" "DH_POLICY_RES=8")
set_target_properties(MainEngine-avx512-pres8 PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/cmake-build-debug")
# AVX2 / AVX-VNNI builds with the 8-bucket residual value net (the CheckerBoard DLL's instruction
# sets; check bit-exactness and speed of the AVX2 residual kernel against MainEngine-avx512-res8).
# Since 2026-12-06 the residual net is the default (DH_VALUE_RES=8): these equal MainEngine / -vnni / -avx512.
# DH_RES_PORTABLE=1 (-res8-portable): the plain C++ reference path, for speed comparisons.
add_executable(MainEngine-res8 ${CMAKE_CURRENT_SOURCE_DIR}/Checkers/CheckerEngineX/main.cpp ${CHeaders} ${CSources})
target_compile_definitions(MainEngine-res8 PUBLIC "USEDB" "DH_VALUE_RES=8")
set_target_properties(MainEngine-res8 PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/cmake-build-debug")
add_executable(MainEngine-vnni-res8 ${CMAKE_CURRENT_SOURCE_DIR}/Checkers/CheckerEngineX/main.cpp ${CHeaders} ${CSources})
target_compile_options(MainEngine-vnni-res8 PRIVATE ${VNNI_FLAGS})
target_compile_definitions(MainEngine-vnni-res8 PUBLIC "USEDB" "DH_VALUE_RES=8")
set_target_properties(MainEngine-vnni-res8 PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/cmake-build-debug")
add_executable(MainEngine-res8-portable ${CMAKE_CURRENT_SOURCE_DIR}/Checkers/CheckerEngineX/main.cpp ${CHeaders} ${CSources})
target_compile_definitions(MainEngine-res8-portable PUBLIC "USEDB" "DH_VALUE_RES=8" "DH_RES_PORTABLE=1")
set_target_properties(MainEngine-res8-portable PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/cmake-build-debug")
# MainEngine-avx512-res8: residual part with 8 piece-count buckets (--residual --res-buckets 8)
add_executable(MainEngine-avx512-res8 ${CMAKE_CURRENT_SOURCE_DIR}/Checkers/CheckerEngineX/main.cpp ${CHeaders} ${CSources})
target_compile_options(MainEngine-avx512-res8 PRIVATE ${AVX512_FLAGS})
target_compile_definitions(MainEngine-avx512-res8 PUBLIC "USEDB" "DH_VALUE_RES=8")
set_target_properties(MainEngine-avx512-res8 PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/cmake-build-debug")
foreach(nb 1 12 32 36 2561 2562 512)
  foreach(kind vb pb)
    set(tgt MainEngine-avx512-${kind}${nb})
    add_executable(${tgt} ${CMAKE_CURRENT_SOURCE_DIR}/Checkers/CheckerEngineX/main.cpp ${CHeaders} ${CSources})
    target_compile_options(${tgt} PRIVATE ${AVX512_FLAGS})
    if (kind STREQUAL "vb")
      target_compile_definitions(${tgt} PUBLIC "USEDB" "DH_VALUE_BUCKETS=${nb}" "DH_VALUE_RES=0")
    else()
      target_compile_definitions(${tgt} PUBLIC "USEDB" "DH_POLICY_BUCKETS=${nb}")
    endif()
    set_target_properties(${tgt} PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/cmake-build-debug")
  endforeach()
endforeach()
add_executable(generator ${CMAKE_CURRENT_SOURCE_DIR}/Checkers/CheckerEngineX/main.cpp ${CHeaders} ${CSources})
target_compile_definitions(generator PUBLIC "GENERATOR")
if (UNIX)
target_compile_definitions(MainEngine PUBLIC "USEDB")
#add_executable(Simd ${CMAKE_CURRENT_SOURCE_DIR}/Checkers/CheckerEngineX/Simd.cpp)
add_executable(perft_check ${CMAKE_CURRENT_SOURCE_DIR}/Checkers/CheckerEngineX/Checks/perft_check.cpp ${CHeaders} ${CSources})
endif()

if(WIN32)
  set(WIN32_STATIC_PTHREAD
    -Wl,-Bstatic,--whole-archive -lwinpthread -Wl,--no-whole-archive,-Bdynamic
  )
  # CheckerBoard engines: building the target "Dark" produces three DLLs,
  # DarkHorse-<version>-avx2.dll, -vnni.dll (AVX-VNNI, see MainEngine-vnni) and
  # -avx512.dll (see MainEngine-avx512). The version is also the one CheckerBoard
  # shows ("name").
  set(DARKHORSE_VERSION "1.1")
  foreach(variant avx2 vnni avx512)
    add_library(Dark-${variant} SHARED ${CMAKE_CURRENT_SOURCE_DIR}/Checkers/CheckerEngineX/CheckerBoard.cpp ${CMAKE_CURRENT_SOURCE_DIR}/Checkers/CheckerEngineX/CheckerBoard.h ${CHeaders} ${CSources})
    target_compile_definitions(Dark-${variant} PUBLIC "CHECKERBOARD" "DARKHORSE_VERSION=\"${DARKHORSE_VERSION}\"")
    set_target_properties(Dark-${variant} PROPERTIES PREFIX "" OUTPUT_NAME "DarkHorse-${DARKHORSE_VERSION}-${variant}")
    target_link_libraries(Dark-${variant} ${CMAKE_CURRENT_SOURCE_DIR}/Checkers/CheckerEngineX/egdb64.lib ${WIN32_STATIC_PTHREAD})
  endforeach()
  target_compile_options(Dark-vnni PRIVATE ${VNNI_FLAGS})
  target_compile_options(Dark-avx512 PRIVATE ${AVX512_FLAGS})
  add_custom_target(Dark DEPENDS Dark-avx2 Dark-vnni Dark-avx512)
  target_compile_definitions(MainEngine PUBLIC "USEDB")

  add_library(RustDll SHARED ${CMAKE_CURRENT_SOURCE_DIR}/Checkers/CheckerEngineX/helper.h ${CMAKE_CURRENT_SOURCE_DIR}/Checkers/CheckerEngineX/helper.cpp ${CHeaders} ${CSources})

  target_link_libraries(MainEngine ${CMAKE_CURRENT_SOURCE_DIR}/Checkers/CheckerEngineX/egdb64.lib ${WIN32_STATIC_PTHREAD})
  target_link_libraries(MainEngine-vnni ${CMAKE_CURRENT_SOURCE_DIR}/Checkers/CheckerEngineX/egdb64.lib ${WIN32_STATIC_PTHREAD})
  target_link_libraries(MainEngine-avx512 ${CMAKE_CURRENT_SOURCE_DIR}/Checkers/CheckerEngineX/egdb64.lib ${WIN32_STATIC_PTHREAD})
  target_link_libraries(RustDll ${CMAKE_CURRENT_SOURCE_DIR}/Checkers/CheckerEngineX/egdb64.lib )
endif()
add_executable(sparse_opt ${CMAKE_CURRENT_SOURCE_DIR}/Checkers/CheckerEngineX/test.cpp ${CHeaders} ${CSources})
target_compile_definitions(sparse_opt PUBLIC "SPARSEOPT")


if (UNIX)
    add_library(RustDll SHARED ${CMAKE_CURRENT_SOURCE_DIR}/Checkers/CheckerEngineX/helper.h ${CMAKE_CURRENT_SOURCE_DIR}/Checkers/CheckerEngineX/helper.cpp ${CHeaders} ${CSources})
    add_executable(Train ${CMAKE_CURRENT_SOURCE_DIR}/Training/main.cpp ${THeaders} ${TSources} ${CHeaders} ${CSources})
    add_executable(Permutation ${CMAKE_CURRENT_SOURCE_DIR}/Training/permutation.cpp ${THeaders} ${TSources} ${CHeaders} ${CSources})
    # packs a .quant net into the compressed .dhn format embedded in the engine (NetPack.h)
    add_executable(NetPack ${CMAKE_CURRENT_SOURCE_DIR}/Checkers/CheckerEngineX/netpack_tool.cpp)
    # opening-book generator (drop-out expansion over MainEngine --book_worker processes)
    add_executable(BookGen ${CMAKE_CURRENT_SOURCE_DIR}/Training/BookGen.cpp ${CHeaders} ${CSources})
    set_target_properties(BookGen PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/cmake-build-debug")
    set_target_properties(NetPack PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/cmake-build-debug")
    set_target_properties(Train PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/cmake-build-debug")
    set_target_properties(perft_check PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/cmake-build-debug")
    set_target_properties(sparse_opt PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/cmake-build-debug")
endif ()
set_target_properties(MainEngine PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/cmake-build-debug")
set_target_properties(MainEngine-vnni PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/cmake-build-debug")
set_target_properties(generator PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/cmake-build-debug")

