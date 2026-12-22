# DarkHorse-MCTS (research engine): MCTS with the transformer net (policy and value head), no NNUE nets. Built
# only with -DDH_MCTS=ON (root CMakeLists.txt):
#   cmake -DDH_MCTS=ON . && cmake --build . --target DarkHorse-MCTS
# Targets:
#   DarkHorse-MCTS      every back end of the policy net: LibTorch, TensorRT (optional), the own CUDA kernels
#   DarkHorse-MCTS-own  the own CUDA kernels only: no LibTorch and no TensorRT at build or run time, just the
#                       NVIDIA driver (libcuda.so.1, loaded at run time); also built when there is no LibTorch
#   TfTest              tests and timings of the own back end against its CPU reference (TfTest.cpp)
#   PtxGen              build tool: tf_kernels.cu -> tf_kernels.ptx with NVRTC (Linux)
#   DarkMCTS            Windows only: the CheckerBoard DLL DarkHorse-MCTS-<version>.dll (CheckerBoardMcts.cpp):
#                       the own back end with the net's weights (-DDH_MCTS_NET=NAME.dht) and the kernels
#                       embedded; needs the NVIDIA driver and egdb64.dll at run time
# LibTorch: by default the one inside the training venv's torch package (headers + shared libraries,
# CUDA included); another one with -DDH_TORCH_DIR=<folder with include/ and lib/>.
# TensorRT (optional, faster GPU inference): by default the pip package of the training venv
# (pip install --no-deps tensorrt-cu12 tensorrt_cu12_libs tensorrt_cu12_bindings) with the C++ headers of the
# same version copied into its folder as include/ (the pip package has none; they are the include/ folder of
# github.com/NVIDIA/TensorRT at the tag of that version, e.g. v11.5). The CUDA runtime headers come from the
# venv too (nvidia-cuda-runtime-cu12, and nvidia-cuda-nvcc-cu12 of the same version for crt/host_defines.h:
# pip install --no-deps nvidia-cuda-nvcc-cu12==12.6.77). Without all of it: LibTorch only.
set(DH_TORCH_DIR "$ENV{HOME}/training/lib/python3.12/site-packages/torch" CACHE PATH
    "LibTorch folder (include/torch/script.h, lib/libtorch.so), e.g. the torch package of a Python venv")

# LibTorch uses the shared libstdc++: its target must not link libstdc++ statically as the other
# engines do (two copies of the C++ runtime in one process). The assembler path for INCBIN stays.
set_directory_properties(PROPERTIES LINK_OPTIONS "-Wa,-I${CMAKE_SOURCE_DIR}")

set(MCTS_DIR ${CMAKE_CURRENT_SOURCE_DIR})

# --- the own CUDA back end (TfCuda.h): library dh_tf -------------------------------------------------------
# Its kernels are embedded as PTX text (tf_kernels.ptx, made from tf_kernels.cu by PtxGen with NVRTC, the
# CUDA compiler library). The PTX file is in the repository, so a build needs nothing from CUDA. When NVRTC is
# found (pip package nvidia-cuda-nvrtc-cu12, e.g. in the training venv; -DDH_NVRTC=.../libnvrtc.so.12), the
# build compiles tf_kernels.cu itself, embeds that and refreshes the file in the repository.
set(DH_NVRTC "" CACHE FILEPATH "libnvrtc.so.N of the CUDA toolkit or of nvidia-cuda-nvrtc-cu12 (optional)")
set(DH_NVRTC_LIB "${DH_NVRTC}")
if (UNIX)
  add_executable(PtxGen ${MCTS_DIR}/tools/PtxGen.cpp)
  target_link_libraries(PtxGen PRIVATE ${CMAKE_DL_LIBS})
  set_target_properties(PtxGen PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${DH_BIN_DIR}" INTERPROCEDURAL_OPTIMIZATION OFF)
  if (NOT DH_NVRTC_LIB)
    file(GLOB DH_NVRTC_FOUND "${DH_TORCH_DIR}/../nvidia/cuda_nvrtc/lib/libnvrtc.so.[0-9]*")
    if (DH_NVRTC_FOUND)
      list(GET DH_NVRTC_FOUND 0 DH_NVRTC_LIB)
    endif()
  endif()
endif()
if (UNIX AND DH_NVRTC_LIB AND EXISTS "${DH_NVRTC_LIB}")
  set(DH_TF_PTX "${CMAKE_CURRENT_BINARY_DIR}/tf_kernels.ptx")
  add_custom_command(OUTPUT "${DH_TF_PTX}"
    COMMAND PtxGen --nvrtc "${DH_NVRTC_LIB}" --global-loads-cg "${MCTS_DIR}/tf_kernels.cu" "${DH_TF_PTX}"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${DH_TF_PTX}" "${MCTS_DIR}/tf_kernels.ptx"
    DEPENDS "${MCTS_DIR}/tf_kernels.cu" PtxGen
    COMMENT "tf_kernels.cu -> tf_kernels.ptx (NVRTC)" VERBATIM)
  message(STATUS "DH_MCTS: kernels compiled with ${DH_NVRTC_LIB}")
else()
  set(DH_TF_PTX "${MCTS_DIR}/tf_kernels.ptx")
  message(STATUS "DH_MCTS: no NVRTC (-DDH_NVRTC=.../libnvrtc.so.12): the kernels are taken from tf_kernels.ptx "
                 "as it is in the repository")
endif()
add_library(dh_tf STATIC ${MCTS_DIR}/TfCuda.cpp ${MCTS_DIR}/TfWeights.cpp ${MCTS_DIR}/TfRef.cpp
            ${MCTS_DIR}/CudaDriver.cpp ${MCTS_DIR}/TfCuda.h ${MCTS_DIR}/TfWeights.h ${MCTS_DIR}/TfRef.h
            ${MCTS_DIR}/CudaDriver.h)
target_include_directories(dh_tf PUBLIC ${MCTS_DIR})
if (UNIX)
  target_link_libraries(dh_tf PUBLIC ${CMAKE_DL_LIBS} pthread)
endif()
set_source_files_properties(${MCTS_DIR}/TfCuda.cpp PROPERTIES
  COMPILE_DEFINITIONS "DH_TF_PTX_FILE=\"${DH_TF_PTX}\""
  OBJECT_DEPENDS "${DH_TF_PTX}")

add_executable(TfTest ${MCTS_DIR}/TfTest.cpp)
target_link_libraries(TfTest PRIVATE dh_tf)
set_target_properties(TfTest PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${DH_BIN_DIR}")
if (WIN32)
  target_link_libraries(TfTest PRIVATE ${WIN32_STATIC_PTHREAD})
  target_link_options(TfTest PRIVATE -static-libstdc++ -static-libgcc)
endif()

# --- the engines -------------------------------------------------------------------------------------------
# Of the alpha-beta engine (Checkers/CheckerEngineX) only positions, moves, the move generator (headers) and
# the endgame database: no search, no NNUE code, no embedded nets.
set(MCTS_ENGINE_X ${CMAKE_SOURCE_DIR}/Checkers/CheckerEngineX)
set(MCTS_CORE ${MCTS_DIR}/Mcts.cpp ${MCTS_DIR}/PolicyNet.cpp ${MCTS_DIR}/Mcts.h ${MCTS_DIR}/PolicyNet.h
    ${MCTS_ENGINE_X}/Position.cpp ${MCTS_ENGINE_X}/Move.cpp ${MCTS_ENGINE_X}/MoveListe.cpp
    ${MCTS_ENGINE_X}/Line.cpp ${MCTS_ENGINE_X}/Endgame.cpp ${MCTS_ENGINE_X}/EndgameRoot.cpp)
set(MCTS_SOURCES ${MCTS_DIR}/main.cpp ${MCTS_CORE})

# --- Windows: the CheckerBoard DLL -------------------------------------------------------------------------
# DarkHorse-MCTS-<version>.dll = CheckerBoardMcts.cpp + the search + the own back end, with the weights of
# DH_MCTS_NET (a NAME.dht file of export_transformer.py) and the kernels embedded. Nothing else of the
# alpha-beta engine than MCTS_CORE; no NNUE nets. -DDH_TEST_REGISTRY=ON: a test build whose "set" commands
# stay in memory (never in the registry).
if (WIN32)
  if (NOT DEFINED DH_MCTS_VERSION)   # -DDH_MCTS_VERSION=X: file name and engine name (e.g. two nets side by side)
    set(DH_MCTS_VERSION "0.1")
  endif()
  set(DH_MCTS_NET "${CMAKE_SOURCE_DIR}/Training/Networks/mcts/default.dht" CACHE FILEPATH
      "weights file (NAME.dht) embedded in the CheckerBoard DLL of the MCTS engine")
  if (NOT EXISTS "${DH_MCTS_NET}")
    message(FATAL_ERROR "DH_MCTS: no weights file ${DH_MCTS_NET} for the CheckerBoard DLL (-DDH_MCTS_NET=NAME.dht)")
  endif()
  get_filename_component(DH_MCTS_NET_NAME "${DH_MCTS_NET}" NAME_WE)
  # int8 operands (NAME.q8 next to NAME.dht, export_q8.py): embedded and used for the four big products of
  # every block; -DDH_MCTS_INT8=OFF = fp16 only (a smaller DLL)
  option(DH_MCTS_INT8 "MCTS DLL: embed NAME.q8 and compute the big products with int8 operands" ON)
  get_filename_component(DH_MCTS_NET_DIR "${DH_MCTS_NET}" DIRECTORY)
  set(DH_MCTS_Q8 "${DH_MCTS_NET_DIR}/${DH_MCTS_NET_NAME}.q8")
  if (DH_MCTS_INT8 AND NOT EXISTS "${DH_MCTS_Q8}")
    message(FATAL_ERROR "DH_MCTS: no int8 file ${DH_MCTS_Q8} next to the weights (export_q8.py), or -DDH_MCTS_INT8=OFF")
  endif()
  # a slim weights file (Training/scripts/slim_dht.py: the big products only as int8 operands, header field 12
  # = fp16 + 256) works only with its NAME.q8: ~32 MB instead of ~83 MB for the 8 x 512
  file(READ "${DH_MCTS_NET}" DH_MCTS_HEAD LIMIT 52 HEX)
  string(SUBSTRING "${DH_MCTS_HEAD}" 98 2 DH_MCTS_SLIM_BYTE)
  if (DH_MCTS_SLIM_BYTE STREQUAL "01" AND NOT DH_MCTS_INT8)
    message(FATAL_ERROR "DH_MCTS: ${DH_MCTS_NET} is a slim weights file (big products only as int8): needs DH_MCTS_INT8=ON")
  endif()
  if (DH_MCTS_SLIM_BYTE STREQUAL "01")
    message(STATUS "DH_MCTS: slim weights file (big products only as int8 operands)")
  endif()
  option(DH_TEST_REGISTRY "MCTS DLL: test build, settings in memory only" OFF)
  add_library(DarkMCTS SHARED ${MCTS_DIR}/CheckerBoardMcts.cpp ${MCTS_CORE})
  target_include_directories(DarkMCTS PRIVATE ${MCTS_DIR})
  target_compile_definitions(DarkMCTS PRIVATE "DH_MCTS_VERSION=\"${DH_MCTS_VERSION}\""
    "DH_MCTS_EMBED_NAME=\"${DH_MCTS_NET_NAME}\"")
  set(DH_MCTS_DLL_NAME "DarkHorse-MCTS-${DH_MCTS_VERSION}")
  # -DDH_MCTS_POLICY_PLAYER=ON: the pure policy player instead (one net evaluation per move, no search),
  # DarkHorse-Policy-<version>.dll with its own registry key
  option(DH_MCTS_POLICY_PLAYER "MCTS DLL: build the pure policy player (DarkHorse-Policy-<version>.dll)" OFF)
  if (DH_MCTS_POLICY_PLAYER)
    target_compile_definitions(DarkMCTS PRIVATE DH_MCTS_POLICY_PLAYER)
    set(DH_MCTS_DLL_NAME "DarkHorse-Policy-${DH_MCTS_VERSION}")
  endif()
  if (DH_TEST_REGISTRY) # its own file name: never mistaken for (or left in place of) the real DLL
    target_compile_definitions(DarkMCTS PRIVATE DH_TEST_REGISTRY)
    set(DH_MCTS_DLL_NAME "${DH_MCTS_DLL_NAME}-test")
  endif()
  if (DH_MCTS_INT8)
    set_source_files_properties(${MCTS_DIR}/CheckerBoardMcts.cpp PROPERTIES
      COMPILE_DEFINITIONS "DH_MCTS_EMBED_NET=\"${DH_MCTS_NET}\";DH_MCTS_EMBED_Q8=\"${DH_MCTS_Q8}\""
      OBJECT_DEPENDS "${DH_MCTS_NET};${DH_MCTS_Q8}")
  else()
    set_source_files_properties(${MCTS_DIR}/CheckerBoardMcts.cpp PROPERTIES
      COMPILE_DEFINITIONS "DH_MCTS_EMBED_NET=\"${DH_MCTS_NET}\""
      OBJECT_DEPENDS "${DH_MCTS_NET}")
  endif()
  set_target_properties(DarkMCTS PROPERTIES PREFIX "" OUTPUT_NAME "${DH_MCTS_DLL_NAME}"
    RUNTIME_OUTPUT_DIRECTORY "${DH_BIN_DIR}")
  target_link_libraries(DarkMCTS PRIVATE dh_tf ${MCTS_ENGINE_X}/egdb64.lib ${WIN32_STATIC_PTHREAD} advapi32)
  target_link_options(DarkMCTS PRIVATE -static-libstdc++ -static-libgcc -s)
  return()
endif()
function(dh_mcts_engine target)
  add_executable(${target} ${MCTS_SOURCES})
  target_include_directories(${target} PRIVATE ${MCTS_DIR})
  # the net used without --net: Training/Networks/mcts/default.pt (a link to the exported net of choice)
  target_compile_definitions(${target} PRIVATE
    DH_MCTS_DEFAULT_NET="${CMAKE_SOURCE_DIR}/Training/Networks/mcts/default.pt")
  target_link_libraries(${target} PRIVATE dh_tf)
  set_target_properties(${target} PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${DH_BIN_DIR}")
endfunction()

# the own back end alone: the C++ runtime linked statically like the other engines
dh_mcts_engine(DarkHorse-MCTS-own)
target_link_options(DarkHorse-MCTS-own PRIVATE -static-libstdc++ -static-libgcc)

if (NOT EXISTS "${DH_TORCH_DIR}/include/torch/script.h" OR NOT EXISTS "${DH_TORCH_DIR}/lib/libtorch.so")
  message(STATUS "DH_MCTS: no LibTorch in ${DH_TORCH_DIR} (-DDH_TORCH_DIR=...): only DarkHorse-MCTS-own is built")
  return()
endif()
dh_mcts_engine(DarkHorse-MCTS)
target_compile_definitions(DarkHorse-MCTS PRIVATE DH_MCTS_TORCH)
# only PolicyNet.cpp sees LibTorch (its headers are large and define many names)
set_source_files_properties(${MCTS_DIR}/PolicyNet.cpp PROPERTIES
  INCLUDE_DIRECTORIES "${DH_TORCH_DIR}/include;${DH_TORCH_DIR}/include/torch/csrc/api/include"
  COMPILE_OPTIONS "-Wno-deprecated-declarations")

# libtorch_cuda registers its kernels from static initialisers: it must stay linked although the
# program references none of its symbols (--no-as-needed)
set(DH_TORCH_LIBS torch torch_cpu c10)
if (EXISTS "${DH_TORCH_DIR}/lib/libtorch_cuda.so")
  list(APPEND DH_TORCH_LIBS torch_cuda c10_cuda)
else()
  message(STATUS "DH_MCTS: LibTorch without CUDA (${DH_TORCH_DIR}): the policy net will run on the CPU")
endif()
target_link_directories(DarkHorse-MCTS PRIVATE "${DH_TORCH_DIR}/lib")
target_link_libraries(DarkHorse-MCTS PRIVATE -Wl,--no-as-needed ${DH_TORCH_LIBS} -Wl,--as-needed)
set(DH_MCTS_RPATH "${DH_TORCH_DIR}/lib")

# TensorRT back end (PolicyNetTrt.cpp): libraries by their full names (the pip package has no libnvinfer.so link)
set(DH_TRT_DIR "${DH_TORCH_DIR}/../tensorrt_libs" CACHE PATH
    "TensorRT folder (libnvinfer.so.N, libnvonnxparser.so.N, include/NvInfer.h); optional")
set(DH_CUDA_RT_DIR "${DH_TORCH_DIR}/../nvidia/cuda_runtime" CACHE PATH
    "CUDA runtime folder (include/cuda_runtime_api.h, lib/libcudart.so.N); needed for TensorRT")
set(DH_CUDA_CRT_DIR "${DH_TORCH_DIR}/../nvidia/cuda_nvcc/include" CACHE PATH
    "folder with crt/host_defines.h (CUDA compiler package); needed for TensorRT")
file(GLOB DH_TRT_NVINFER "${DH_TRT_DIR}/libnvinfer.so.[0-9]*")
file(GLOB DH_TRT_PARSER "${DH_TRT_DIR}/libnvonnxparser.so.[0-9]*")
file(GLOB DH_CUDART "${DH_CUDA_RT_DIR}/lib/libcudart.so.[0-9]*")
if (DH_TRT_NVINFER AND DH_TRT_PARSER AND DH_CUDART AND EXISTS "${DH_TRT_DIR}/include/NvInfer.h"
    AND EXISTS "${DH_TRT_DIR}/include/NvOnnxParser.h" AND EXISTS "${DH_CUDA_RT_DIR}/include/cuda_runtime_api.h"
    AND EXISTS "${DH_CUDA_CRT_DIR}/crt/host_defines.h")
  list(GET DH_TRT_NVINFER 0 DH_TRT_NVINFER)
  list(GET DH_TRT_PARSER 0 DH_TRT_PARSER)
  list(GET DH_CUDART 0 DH_CUDART)
  message(STATUS "DH_MCTS: TensorRT back end with ${DH_TRT_NVINFER}")
  target_sources(DarkHorse-MCTS PRIVATE ${MCTS_DIR}/PolicyNetTrt.cpp ${MCTS_DIR}/PolicyNetTrt.h)
  target_compile_definitions(DarkHorse-MCTS PRIVATE DH_MCTS_TRT)
  set_source_files_properties(${MCTS_DIR}/PolicyNetTrt.cpp PROPERTIES
    INCLUDE_DIRECTORIES "${DH_TRT_DIR}/include;${DH_CUDA_RT_DIR}/include;${DH_CUDA_CRT_DIR}"
    COMPILE_OPTIONS "-Wno-deprecated-declarations")
  target_link_libraries(DarkHorse-MCTS PRIVATE ${DH_TRT_NVINFER} ${DH_TRT_PARSER} ${DH_CUDART})
  list(APPEND DH_MCTS_RPATH "${DH_TRT_DIR}" "${DH_CUDA_RT_DIR}/lib")
else()
  message(STATUS "DH_MCTS: no TensorRT (libraries + include/NvInfer.h in ${DH_TRT_DIR}, CUDA runtime in "
                 "${DH_CUDA_RT_DIR}, crt/host_defines.h in ${DH_CUDA_CRT_DIR}): DarkHorse-MCTS is built with "
                 "LibTorch only")
endif()

set_target_properties(DarkHorse-MCTS PROPERTIES
  BUILD_RPATH "${DH_MCTS_RPATH}"
  INSTALL_RPATH "${DH_MCTS_RPATH}")
