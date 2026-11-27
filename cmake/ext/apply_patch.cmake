# Apply ${PATCH} (patch -p1) in the current directory unless it is already applied (re-populate safe).
# usage: cmake -DPATCH=<file> -P apply_patch.cmake
execute_process(COMMAND patch -p1 -R --dry-run --batch -s -i ${PATCH} RESULT_VARIABLE already OUTPUT_QUIET ERROR_QUIET)
if(already EQUAL 0)
    return()
endif()
execute_process(COMMAND patch -p1 --forward --batch -s -i ${PATCH} RESULT_VARIABLE result)
if(NOT result EQUAL 0)
    message(FATAL_ERROR "patch failed (${result}): ${PATCH}")
endif()
