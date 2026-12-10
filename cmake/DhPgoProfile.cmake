# PGO stage 1 of one target, run by the build (see DhPgo.cmake): runs the instrumented twin,
# checks that every compiled source wrote its profile file, makes the profile the one the
# compilation of TARGET reads (DATA) and writes STAMP, the header every object of TARGET includes
# (so they are compiled again with the new profile).
# -D: TARGET RAW DATA RUN COPY SOURCES BIN_DIR STAMP (RUN, COPY, SOURCES: "|"-separated lists)
cmake_minimum_required(VERSION 3.15)
string(REPLACE "|" ";" run "${RUN}")
string(REPLACE "|" ";" copy "${COPY}")
string(REPLACE "|" ";" sources "${SOURCES}")

file(REMOVE_RECURSE "${RAW}") # the profile of one run (libgcov adds to existing files)
file(MAKE_DIRECTORY "${RAW}")
foreach(f IN LISTS copy)
  file(COPY "${f}" DESTINATION "${BIN_DIR}")
endforeach()
execute_process(COMMAND ${run} WORKING_DIRECTORY "${BIN_DIR}" RESULT_VARIABLE rc
                OUTPUT_VARIABLE out ERROR_VARIABLE err)
if (NOT rc EQUAL 0)
  message(FATAL_ERROR "PGO: the profile run of ${TARGET} failed (${rc}): ${run}\n${out}\n${err}\n"
                      "(build with -DDH_PGO=OFF to skip PGO)")
endif()

# one profile file per compiled source, named ...pgo#<file name>.gcda (any folders before it
# depend on the platform; the compilation of TARGET uses the same names)
file(GLOB_RECURSE profile RELATIVE "${RAW}" "${RAW}/*.gcda")
set(missing)
foreach(s IN LISTS sources)
  set(found OFF)
  foreach(f IN LISTS profile)
    string(LENGTH "${f}" lf)
    string(LENGTH "pgo#${s}.gcda" ls)
    if (lf GREATER_EQUAL ls)
      math(EXPR start "${lf} - ${ls}")
      string(SUBSTRING "${f}" ${start} -1 tail)
      if (tail STREQUAL "pgo#${s}.gcda")
        set(found ON)
        break()
      endif()
    endif()
  endforeach()
  if (NOT found)
    list(APPEND missing "${s}")
  endif()
endforeach()
list(LENGTH profile n)
if (n EQUAL 0 OR missing)
  message(FATAL_ERROR "PGO: the profile run of ${TARGET} wrote ${n} profile files (in ${RAW}); "
                      "missing: ${missing}. Build with -DDH_PGO=OFF to skip PGO.")
endif()
file(REMOVE_RECURSE "${DATA}")
get_filename_component(data_parent "${DATA}" DIRECTORY)
file(MAKE_DIRECTORY "${data_parent}")
file(RENAME "${RAW}" "${DATA}")

string(REGEX MATCH "bench nodes [0-9]+" bench "${out}")
message(STATUS "PGO: ${TARGET} profiled (${n} profile files; ${bench})")
string(TIMESTAMP now "%Y-%m-%d %H:%M:%S")
file(WRITE "${STAMP}" "// PGO profile of ${TARGET} (${n} files, ${bench}), ${now}\n")
