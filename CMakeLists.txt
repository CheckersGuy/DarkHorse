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
# the nets embedded with INCBIN (.incbin "x.dhn") are in the source folder: the assembler looks
# there from any build folder (with LTO the assembler runs at link time)
add_compile_options("-Wa,-I${CMAKE_CURRENT_SOURCE_DIR}")
add_link_options("-Wa,-I${CMAKE_CURRENT_SOURCE_DIR}")
include_directories("${CMAKE_CURRENT_SOURCE_DIR}/Checkers/CheckerEngineX")

# Two-stage PGO of the engine builds and the CheckerBoard DLLs (cmake/DhPgo.cmake; -DDH_PGO=OFF
# for plain builds). The tools (Train, BookGen, NetPack, Permutation, generator, perft_check,
# sparse_opt, RustDll) are plain builds: they do not search in-process.
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/DhPgo.cmake)
set(DH_BIN_DIR "${CMAKE_CURRENT_SOURCE_DIR}/cmake-build-debug") # where the binaries go
if (WIN32)
  set(DH_PGO_COPY "${CMAKE_CURRENT_SOURCE_DIR}/egdb64.dll") # the engines load it at startup
endif()
# nets for the profile runs of experiment builds that need --value_file / --policy_file
set(DH_NETS "${CMAKE_CURRENT_SOURCE_DIR}/Training/Networks")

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
  file(GLOB EGDB_LINUX_SRC ${EGDB_LINUX}/egdb/*.cpp ${EGDB_LINUX}/engine/*.cpp ${EGDB_LINUX}/builddb/*.cpp
       ${EGDB_LINUX}/huffman/*.cpp ${EGDB_LINUX}/repair/*.cpp)   # huffman / repair: the DTW driver
  add_library(egdb_linux STATIC ${EGDB_LINUX_SRC} ${EGDB_LINUX}/linux_glue.cpp)
  target_include_directories(egdb_linux BEFORE PRIVATE ${EGDB_LINUX}/shim ${EGDB_LINUX}/egdb ${EGDB_LINUX}/engine ${EGDB_LINUX}/builddb
                             ${EGDB_LINUX}/huffman ${EGDB_LINUX}/repair ${EGDB_LINUX}/packed_array)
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
# the nets embedded with INCBIN (main.cpp, CheckerBoard.cpp): a changed net file recompiles them
file(GLOB DH_EMBEDDED_NETS "${CMAKE_CURRENT_SOURCE_DIR}/*.dhn" "${CMAKE_CURRENT_SOURCE_DIR}/*.perm")
set_source_files_properties("${CMAKE_CURRENT_SOURCE_DIR}/Checkers/CheckerEngineX/main.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/Checkers/CheckerEngineX/CheckerBoard.cpp"
  PROPERTIES OBJECT_DEPENDS "${DH_EMBEDDED_NETS}")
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
set_target_properties(MainEngine-avx512 PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${DH_BIN_DIR}")
# "Engines" builds the three engine variants (AVX2, AVX-VNNI, AVX-512), as "Dark" builds the three
# CheckerBoard DLLs; "MainEngine" alone is the AVX2 build
add_custom_target(Engines DEPENDS MainEngine MainEngine-vnni MainEngine-avx512)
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
  set_target_properties(${tgt} PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${DH_BIN_DIR}")
endforeach()
# Dual-activation build: MainEngine-avx512-dual (value net trained with --dual-act, needs --value_file;
# kept for the 4B net, owner 2026-12-03)
add_executable(MainEngine-avx512-dual ${CMAKE_CURRENT_SOURCE_DIR}/Checkers/CheckerEngineX/main.cpp ${CHeaders} ${CSources})
target_compile_options(MainEngine-avx512-dual PRIVATE ${AVX512_FLAGS})
target_compile_definitions(MainEngine-avx512-dual PUBLIC "USEDB" "DH_VALUE_DUAL=1" "DH_VALUE_RES=0")
set_target_properties(MainEngine-avx512-dual PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${DH_BIN_DIR}")
# Plain value-net build: MainEngine-avx512-plain (hidden layers without the residual stack, the
# architecture of the nets before 2026-12-06, e.g. value2048_1B40.quant; needs --value_file)
add_executable(MainEngine-avx512-plain ${CMAKE_CURRENT_SOURCE_DIR}/Checkers/CheckerEngineX/main.cpp ${CHeaders} ${CSources})
target_compile_options(MainEngine-avx512-plain PRIVATE ${AVX512_FLAGS})
target_compile_definitions(MainEngine-avx512-plain PUBLIC "USEDB" "DH_VALUE_RES=0")
set_target_properties(MainEngine-avx512-plain PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${DH_BIN_DIR}")
# Residual-stack build: MainEngine-avx512-res (value net trained with --residual, needs --value_file)
add_executable(MainEngine-avx512-res ${CMAKE_CURRENT_SOURCE_DIR}/Checkers/CheckerEngineX/main.cpp ${CHeaders} ${CSources})
target_compile_options(MainEngine-avx512-res PRIVATE ${AVX512_FLAGS})
target_compile_definitions(MainEngine-avx512-res PUBLIC "USEDB" "DH_VALUE_RES=128")
set_target_properties(MainEngine-avx512-res PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${DH_BIN_DIR}")
# MainEngine-avx512-pres8: policy net with the 8-bucket residual stack (train_policy.py --residual
# --res-buckets 8; needs --policy_file); -res8-pres8: both nets residual (value --value_file too)
add_executable(MainEngine-avx512-pres8 ${CMAKE_CURRENT_SOURCE_DIR}/Checkers/CheckerEngineX/main.cpp ${CHeaders} ${CSources})
target_compile_options(MainEngine-avx512-pres8 PRIVATE ${AVX512_FLAGS})
target_compile_definitions(MainEngine-avx512-pres8 PUBLIC "USEDB" "DH_POLICY_RES=8")
set_target_properties(MainEngine-avx512-pres8 PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${DH_BIN_DIR}")
# MainEngine-avx512-pft: policy net with 1024 from-to outputs, judges captures too (train_policy.py --ft-head;
# needs --policy_file; POLICY_CAPTURES 1 orders captures by the policy)
add_executable(MainEngine-avx512-pft ${CMAKE_CURRENT_SOURCE_DIR}/Checkers/CheckerEngineX/main.cpp ${CHeaders} ${CSources})
target_compile_options(MainEngine-avx512-pft PRIVATE ${AVX512_FLAGS})
target_compile_definitions(MainEngine-avx512-pft PUBLIC "USEDB" "DH_POLICY_OUT=1024")
set_target_properties(MainEngine-avx512-pft PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${DH_BIN_DIR}")
# AVX2 / AVX-VNNI builds with the 8-bucket residual value net (the CheckerBoard DLL's instruction
# sets; check bit-exactness and speed of the AVX2 residual kernel against MainEngine-avx512-res8).
# Since 2026-12-06 the residual net is the default (DH_VALUE_RES=8): these equal MainEngine / -vnni / -avx512.
# DH_RES_PORTABLE=1 (-res8-portable): the plain C++ reference path, for speed comparisons.
add_executable(MainEngine-res8 ${CMAKE_CURRENT_SOURCE_DIR}/Checkers/CheckerEngineX/main.cpp ${CHeaders} ${CSources})
target_compile_definitions(MainEngine-res8 PUBLIC "USEDB" "DH_VALUE_RES=8")
set_target_properties(MainEngine-res8 PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${DH_BIN_DIR}")
add_executable(MainEngine-vnni-res8 ${CMAKE_CURRENT_SOURCE_DIR}/Checkers/CheckerEngineX/main.cpp ${CHeaders} ${CSources})
target_compile_options(MainEngine-vnni-res8 PRIVATE ${VNNI_FLAGS})
target_compile_definitions(MainEngine-vnni-res8 PUBLIC "USEDB" "DH_VALUE_RES=8")
set_target_properties(MainEngine-vnni-res8 PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${DH_BIN_DIR}")
add_executable(MainEngine-res8-portable ${CMAKE_CURRENT_SOURCE_DIR}/Checkers/CheckerEngineX/main.cpp ${CHeaders} ${CSources})
target_compile_definitions(MainEngine-res8-portable PUBLIC "USEDB" "DH_VALUE_RES=8" "DH_RES_PORTABLE=1")
set_target_properties(MainEngine-res8-portable PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${DH_BIN_DIR}")
# MainEngine-avx512-res8: residual part with 8 piece-count buckets (--residual --res-buckets 8)
add_executable(MainEngine-avx512-res8 ${CMAKE_CURRENT_SOURCE_DIR}/Checkers/CheckerEngineX/main.cpp ${CHeaders} ${CSources})
target_compile_options(MainEngine-avx512-res8 PRIVATE ${AVX512_FLAGS})
target_compile_definitions(MainEngine-avx512-res8 PUBLIC "USEDB" "DH_VALUE_RES=8")
set_target_properties(MainEngine-avx512-res8 PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${DH_BIN_DIR}")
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
    set_target_properties(${tgt} PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${DH_BIN_DIR}")
  endforeach()
endforeach()
# G (256 buckets: B x kings on the board) with the 8-bit residual net (value4b_G_res8_lk01, 2026-12-08)
foreach(arch avx512 avx2)
 foreach(vb 2562)
  set(tgt MainEngine-${arch}-vb${vb}-res8)
  add_executable(${tgt} ${CMAKE_CURRENT_SOURCE_DIR}/Checkers/CheckerEngineX/main.cpp ${CHeaders} ${CSources})
  if (arch STREQUAL "avx512")
    target_compile_options(${tgt} PRIVATE ${AVX512_FLAGS})
  endif()   # avx2: the global flags, as MainEngine
  target_compile_definitions(${tgt} PUBLIC "USEDB" "DH_VALUE_BUCKETS=${vb}" "DH_VALUE_RES=8")
  set_target_properties(${tgt} PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${DH_BIN_DIR}")
 endforeach()
endforeach()
# PGO of the engine builds (cmake/DhPgo.cmake): the profile run is the bench; experiment builds
# that need --value_file / --policy_file run it with a net of their kind
dh_pgo(MainEngine)
dh_pgo(MainEngine-vnni ISA vnni)
dh_pgo(MainEngine-avx512 ISA avx512)
dh_pgo(MainEngine-res8)
dh_pgo(MainEngine-vnni-res8 ISA vnni)
dh_pgo(MainEngine-res8-portable)
dh_pgo(MainEngine-avx512-res8 ISA avx512)
function(dh_pgo_net tgt isa option net)
  if (net)
    dh_pgo(${tgt} ISA "${isa}" NEEDS "${DH_NETS}/${net}" RUN "@BIN@" --bench "--${option}" "${DH_NETS}/${net}")
  else()
    dh_pgo(${tgt} PLAIN "no net for its profile run")
  endif()
endfunction()
dh_pgo_net(MainEngine-avx512-vl1024 avx512 value_file "")
dh_pgo_net(MainEngine-avx512-vl1536 avx512 value_file value1536_ft8_998.5M_0.quant)
dh_pgo_net(MainEngine-avx512-vl4096 avx512 value_file "")
dh_pgo_net(MainEngine-avx512-dual avx512 value_file "")
dh_pgo_net(MainEngine-avx512-plain avx512 value_file value2048_1B40_998.5M_39.quant)
dh_pgo_net(MainEngine-avx512-res avx512 value_file "")
dh_pgo_net(MainEngine-avx512-pres8 avx512 policy_file policy_res8_1B_998.5M-ema_39.quant)
# -pft: the profile run with a from-to net (pft_profile.quant: a link to the current one; any such net gives the
# profile, it only steers the speed) and captures ordered by the policy, the setting it is tested and used with
dh_pgo(MainEngine-avx512-pft ISA avx512 NEEDS "${DH_NETS}/pft_profile.quant"
       RUN "@BIN@" --bench --policy_file "${DH_NETS}/pft_profile.quant" --POLICY_CAPTURES 1)
set(vb_nets 1 "" 12 buckets_12_Test_C_998.5M_2.quant 32 buckets_32_Test_D_998.5M_2.quant
    36 buckets_36_Test_E_998.5M_2.quant 2561 buckets_256_Test_F_998.5M_2.quant
    2562 buckets_256_Test_G_998.5M_2.quant 512 buckets_512_Test_I_998.5M_2.quant)
foreach(nb 1 12 32 36 2561 2562 512)
  list(FIND vb_nets ${nb} i)
  math(EXPR i "${i} + 1")
  list(GET vb_nets ${i} net)
  dh_pgo_net(MainEngine-avx512-vb${nb} avx512 value_file "${net}")
  dh_pgo_net(MainEngine-avx512-pb${nb} avx512 policy_file "")
endforeach()
dh_pgo_net(MainEngine-avx512-vb2562-res8 avx512 value_file value4b_G_res8_lk01_3997.5M-swa_14.quant)
dh_pgo_net(MainEngine-avx2-vb2562-res8 "" value_file value4b_G_res8_lk01_3997.5M-swa_14.quant)
add_executable(generator ${CMAKE_CURRENT_SOURCE_DIR}/Checkers/CheckerEngineX/main.cpp ${CHeaders} ${CSources})
target_compile_definitions(generator PUBLIC "GENERATOR")
if (UNIX)
target_compile_definitions(MainEngine PUBLIC "USEDB")
#add_executable(Simd ${CMAKE_CURRENT_SOURCE_DIR}/Checkers/CheckerEngineX/Simd.cpp)
add_executable(perft_check ${CMAKE_CURRENT_SOURCE_DIR}/Checkers/CheckerEngineX/Checks/perft_check.cpp ${CHeaders} ${CSources})
# DTW database check (Linux driver: CRCs, distances consistent with the WLD database one move later)
add_executable(dtw_check ${CMAKE_CURRENT_SOURCE_DIR}/Checkers/CheckerEngineX/Checks/dtw_check.cpp ${CHeaders} ${CSources})
# DTW / MTC moves at the root, played out against the databases
add_executable(db_root_check ${CMAKE_CURRENT_SOURCE_DIR}/Checkers/CheckerEngineX/Checks/db_root_check.cpp ${CHeaders} ${CSources})
# moves-left labels from the DTW database (positions <= 8 pieces + the positions after their moves)
add_executable(dtw_label ${CMAKE_CURRENT_SOURCE_DIR}/Checkers/CheckerEngineX/Checks/dtw_label.cpp ${CHeaders} ${CSources})
# move scores of proven moves in a policy file ordered by the DTW distance
add_executable(pol1_dtw ${CMAKE_CURRENT_SOURCE_DIR}/Checkers/CheckerEngineX/Checks/pol1_dtw.cpp ${CHeaders} ${CSources})
endif()

if(WIN32)
  set(WIN32_STATIC_PTHREAD
    -Wl,-Bstatic,--whole-archive -lwinpthread -Wl,--no-whole-archive,-Bdynamic
  )
  # CheckerBoard engines: building the target "Dark" produces three DLLs,
  # DarkHorse-<version>-avx2.dll, -vnni.dll (AVX-VNNI, see MainEngine-vnni) and
  # -avx512.dll (see MainEngine-avx512). The version is also the one CheckerBoard
  # shows ("name").
  set(DARKHORSE_VERSION "1.1.1")
  foreach(variant avx2 vnni avx512)
    add_library(Dark-${variant} SHARED ${CMAKE_CURRENT_SOURCE_DIR}/Checkers/CheckerEngineX/CheckerBoard.cpp ${CMAKE_CURRENT_SOURCE_DIR}/Checkers/CheckerEngineX/CheckerBoard.h ${CHeaders} ${CSources})
    target_compile_definitions(Dark-${variant} PUBLIC "CHECKERBOARD" "DARKHORSE_VERSION=\"${DARKHORSE_VERSION}\"")
    set_target_properties(Dark-${variant} PROPERTIES PREFIX "" OUTPUT_NAME "DarkHorse-${DARKHORSE_VERSION}-${variant}")
    target_link_libraries(Dark-${variant} ${CMAKE_CURRENT_SOURCE_DIR}/Checkers/CheckerEngineX/egdb64.lib ${WIN32_STATIC_PTHREAD})
  endforeach()
  target_compile_options(Dark-vnni PRIVATE ${VNNI_FLAGS})
  target_compile_options(Dark-avx512 PRIVATE ${AVX512_FLAGS})
  # dll_bench DLL: the DLL's bench (dh_bench, the node count of MainEngine --bench); also the
  # profile run of the DLLs' PGO
  add_executable(dll_bench ${CMAKE_CURRENT_SOURCE_DIR}/Checkers/CheckerEngineX/Checks/dll_bench.cpp)
  foreach(variant avx2 vnni avx512)
    set(isa "")
    if (NOT variant STREQUAL "avx2")
      set(isa ${variant})
    endif()
    dh_pgo(Dark-${variant} ISA "${isa}" RUN "$<TARGET_FILE:dll_bench>" "@BIN@" DEPENDS dll_bench)
  endforeach()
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
    set_target_properties(BookGen PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${DH_BIN_DIR}")
    set_target_properties(NetPack PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${DH_BIN_DIR}")
    set_target_properties(Train PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${DH_BIN_DIR}")
    set_target_properties(perft_check PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${DH_BIN_DIR}")
    set_target_properties(sparse_opt PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${DH_BIN_DIR}")
endif ()
set_target_properties(MainEngine PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${DH_BIN_DIR}")
set_target_properties(MainEngine-vnni PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${DH_BIN_DIR}")
set_target_properties(generator PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${DH_BIN_DIR}")


# DarkHorse-MCTS (research engine, Checkers/CheckerEngineMCTS): MCTS with the transformer net on a GPU
# (LibTorch, TensorRT or the engine's own CUDA kernels), policy and value head, no NNUE nets. Off by default:
#   cmake -DDH_MCTS=ON . && cmake --build . --target DarkHorse-MCTS       (Linux, needs LibTorch)
#   cmake -DDH_MCTS=ON . && cmake --build . --target DarkHorse-MCTS-own   (Linux, own kernels only, needs nothing)
#   cmake -DDH_MCTS=ON . && cmake --build . --target DarkMCTS             (Windows: the CheckerBoard DLL
#                                                                           DarkHorse-MCTS-<version>.dll)
option(DH_MCTS "build the MCTS research engine DarkHorse-MCTS / DarkHorse-MCTS-own / the DLL DarkMCTS" OFF)
if (DH_MCTS)
  # generated build files under CMakeFiles/, not in the source folder (the build folder is the repo root)
  add_subdirectory(Checkers/CheckerEngineMCTS "${CMAKE_BINARY_DIR}/CMakeFiles/DarkHorse-MCTS-build")
endif()
