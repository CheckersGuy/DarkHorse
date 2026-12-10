# Two-stage profile-guided optimisation (PGO, GCC) of the engine builds and the CheckerBoard DLLs.
#
# dh_pgo(TARGET [RUN arg...] [NEEDS file...] [ISA avx512|vnni] [DEPENDS target-or-file...]
#        [COPY file...] [PLAIN reason])
#
# Stage 1: TARGET-pgo-gen, the same build as TARGET (its sources, definitions, options and
# libraries, also those set after this call) plus -fprofile-generate, is built and run (RUN;
# @BIN@ = its binary; default "@BIN@ --bench"). Stage 2: TARGET is compiled with the profile
# (-fprofile-use). The search does not change (same bench node count); the gain is speed. A
# change of TARGET's sources rebuilds TARGET-pgo-gen, runs it again and compiles TARGET again
# with the new profile (every object of TARGET includes the stamp header the run writes).
# Call it after TARGET's sources are complete.
#   NEEDS   files the profile run needs (e.g. --value_file nets); one missing -> plain build
#   ISA     instruction set the profile run needs; a build machine without it -> plain build
#   DEPENDS further targets / files the profile run needs (e.g. dll_bench)
#   COPY    files copied next to the instrumented binary before the run; DH_PGO_COPY (set by the
#           CMakeLists, e.g. egdb64.dll on Windows) is added for every target
#   PLAIN   no profile run possible (reason, e.g. no net for an experiment build): plain build
# -DDH_PGO=OFF: plain builds everywhere (faster to build, a few % slower to run).
#
# Profile names: GCC names a source's profile file, and the profile ids of its functions with
# internal linkage (static functions, lambdas, anonymous namespaces), after the auxiliary base
# name, by default the object file's path (CMakeFiles/TARGET.dir/... differs between the two
# stages). Both stages therefore compile with the same -dumpdir: the base name of every source
# is pgo/<file name> in both, and the profile of TARGET-pgo-gen is exactly the one TARGET reads.

option(DH_PGO "two-stage profile-guided optimisation (GCC) of the engine builds" ON)
set(DH_PGO_ROOT "${CMAKE_BINARY_DIR}/CMakeFiles/pgo")
set(DH_PGO_SCRIPT "${CMAKE_CURRENT_LIST_DIR}/DhPgoProfile.cmake")

set(DH_PGO_ACTIVE OFF)
if (DH_PGO)
  if (NOT CMAKE_CXX_COMPILER_ID STREQUAL "GNU" OR CMAKE_CXX_COMPILER_VERSION VERSION_LESS 11)
    message(STATUS "PGO: off (needs GCC 11 or newer, the compiler is ${CMAKE_CXX_COMPILER_ID} "
                   "${CMAKE_CXX_COMPILER_VERSION})")
  else()
    set(DH_PGO_ACTIVE ON)
    # profile file names relative to the build folder (the compilers' working directory), else
    # they hold its whole path; GCC compares with its own form of the working directory
    set(DH_PGO_PREFIX "${CMAKE_BINARY_DIR}")
    if (WIN32)
      string(REPLACE "/" "\\" DH_PGO_PREFIX "${CMAKE_BINARY_DIR}")
    endif()
    # which instruction sets can this machine run (profile runs of the -vnni / -avx512 builds)
    set(cpu_src "${CMAKE_BINARY_DIR}/CMakeFiles/dh_cpu_check.cpp")
    file(WRITE "${cpu_src}" "#include <cstdio>
int main() {
  __builtin_cpu_init();
  const bool avx512 = __builtin_cpu_supports(\"avx512bw\") && __builtin_cpu_supports(\"avx512vl\") &&
                      __builtin_cpu_supports(\"avx512vnni\");
  const bool vnni = __builtin_cpu_supports(\"avxvnni\");
  std::printf(\"%d;%d\", avx512 ? 1 : 0, vnni ? 1 : 0);
  return 0;
}
")
    try_run(dh_cpu_run dh_cpu_compile "${CMAKE_BINARY_DIR}/CMakeFiles/dh_cpu_check" "${cpu_src}"
            RUN_OUTPUT_VARIABLE dh_cpu_out)
    set(DH_CPU_avx512 0)
    set(DH_CPU_vnni 0)
    if (dh_cpu_compile AND dh_cpu_run EQUAL 0)
      list(GET dh_cpu_out 0 DH_CPU_avx512)
      list(GET dh_cpu_out 1 DH_CPU_vnni)
    endif()
    message(STATUS "PGO: on (this CPU runs AVX-512 VNNI code: ${DH_CPU_avx512}, AVX-VNNI: ${DH_CPU_vnni})")
  endif()
endif()

function(dh_pgo tgt)
  if (NOT DH_PGO_ACTIVE)
    return()
  endif()
  cmake_parse_arguments(P "" "ISA;PLAIN" "RUN;NEEDS;DEPENDS;COPY" ${ARGN})
  if (P_PLAIN)
    message(STATUS "PGO: ${tgt} is a plain build (${P_PLAIN})")
    return()
  endif()
  foreach(f IN LISTS P_NEEDS)
    if (NOT EXISTS "${f}")
      message(STATUS "PGO: ${tgt} is a plain build (its profile run needs ${f})")
      return()
    endif()
  endforeach()
  if (P_ISA AND NOT DH_CPU_${P_ISA})
    message(STATUS "PGO: ${tgt} is a plain build (this CPU cannot run its ${P_ISA} code)")
    return()
  endif()
  get_target_property(type ${tgt} TYPE)
  get_target_property(srcs ${tgt} SOURCES)
  set(names) # compiled sources: one profile file each, named after the file name
  foreach(s IN LISTS srcs)
    if (s MATCHES "\\.(c|cc|cpp|cxx)$")
      get_filename_component(name "${s}" NAME)
      if (name IN_LIST names)
        message(STATUS "PGO: ${tgt} is a plain build (two of its sources are named ${name})")
        return()
      endif()
      list(APPEND names "${name}")
    endif()
  endforeach()
  if (NOT P_RUN)
    set(P_RUN "@BIN@" --bench)
  endif()
  list(APPEND P_COPY ${DH_PGO_COPY})

  set(gen ${tgt}-pgo-gen)
  set(raw "${DH_PGO_ROOT}/raw/${tgt}")
  set(data "${DH_PGO_ROOT}/data/${tgt}")
  set(stamp "${DH_PGO_ROOT}/data/${tgt}.pgo.h")
  set(names_flags "SHELL:-dumpdir pgo/") # see "Profile names" above
  set(prefix "-fprofile-prefix-path=${DH_PGO_PREFIX}") # GCC 11 or newer

  # stage 1: the instrumented twin of tgt
  if (type STREQUAL "SHARED_LIBRARY")
    add_library(${gen} SHARED EXCLUDE_FROM_ALL ${srcs})
    string(MAKE_C_IDENTIFIER "${tgt}_EXPORTS" export_symbol)
    set_target_properties(${gen} PROPERTIES PREFIX "" DEFINE_SYMBOL "${export_symbol}")
  else()
    add_executable(${gen} EXCLUDE_FROM_ALL ${srcs})
  endif()
  set_target_properties(${gen} PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${DH_PGO_ROOT}/bin"
                        LIBRARY_OUTPUT_DIRECTORY "${DH_PGO_ROOT}/bin"
                        ARCHIVE_OUTPUT_DIRECTORY "${DH_PGO_ROOT}/lib")
  set(own_flags "^-fprofile-|coverage-mismatch|-dumpdir|\\.pgo\\.h") # tgt's stage-2 flags
  target_compile_definitions(${gen} PRIVATE "$<TARGET_PROPERTY:${tgt},COMPILE_DEFINITIONS>")
  target_include_directories(${gen} PRIVATE "$<TARGET_PROPERTY:${tgt},INCLUDE_DIRECTORIES>")
  target_compile_options(${gen} PRIVATE
    "$<FILTER:$<TARGET_PROPERTY:${tgt},COMPILE_OPTIONS>,EXCLUDE,${own_flags}>"
    "-fprofile-generate=${raw}" -fprofile-update=single ${prefix} "${names_flags}")
  target_link_libraries(${gen} PRIVATE "$<TARGET_PROPERTY:${tgt},LINK_LIBRARIES>")
  target_link_options(${gen} PRIVATE
    "$<FILTER:$<TARGET_PROPERTY:${tgt},LINK_OPTIONS>,EXCLUDE,${own_flags}>"
    "-fprofile-generate=${raw}")

  # the profile run (lists travel as "|"-separated strings through the command line)
  string(REPLACE ";" "|" run "${P_RUN}")
  string(REPLACE "@BIN@" "$<TARGET_FILE:${gen}>" run "${run}")
  string(REPLACE ";" "|" copy "${P_COPY}")
  string(REPLACE ";" "|" sources "${names}")
  add_custom_command(OUTPUT "${stamp}"
    COMMAND "${CMAKE_COMMAND}" "-DTARGET=${tgt}" "-DRAW=${raw}" "-DDATA=${data}" "-DRUN=${run}"
            "-DCOPY=${copy}" "-DSOURCES=${sources}" "-DBIN_DIR=$<TARGET_FILE_DIR:${gen}>"
            "-DSTAMP=${stamp}" -P "${DH_PGO_SCRIPT}"
    DEPENDS ${gen} ${P_DEPENDS} ${P_NEEDS} ${P_COPY} "${DH_PGO_SCRIPT}"
    COMMENT "PGO: profile run of ${tgt}"
    VERBATIM)
  add_custom_target(${tgt}-pgo-profile DEPENDS "${stamp}")
  add_dependencies(${tgt} ${tgt}-pgo-profile)

  # stage 2: tgt with the profile
  # -fprofile-partial-training: code the profile run never executes (tablebase probes, match
  # protocol, CheckerBoard calls) is optimised as without a profile, not for size
  set(use "-fprofile-use=${data}" -fprofile-correction -fprofile-partial-training ${prefix}
      -Wno-error=coverage-mismatch) # a stale profile only drops the functions concerned
  target_compile_options(${tgt} PRIVATE ${use} "${names_flags}" "SHELL:-include \"${stamp}\"")
  target_link_options(${tgt} PRIVATE ${use})
endfunction()
