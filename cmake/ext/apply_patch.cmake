# Apply ${PATCH} (patch -p1) in the current directory unless it is already applied (re-populate safe).
# usage: cmake -DPATCH=<file> -P apply_patch.cmake
# Note: with --batch, `patch -R --dry-run` on an unpatched tree "ignores -R" and succeeds, so it cannot detect an
# applied patch; the reverse check below uses --force, which really tests the reverse.
execute_process(COMMAND patch -p1 --forward --batch --dry-run -s -i ${PATCH} RESULT_VARIABLE clean OUTPUT_QUIET ERROR_QUIET)
if(clean EQUAL 0)
    execute_process(COMMAND patch -p1 --forward --batch -s -i ${PATCH} RESULT_VARIABLE result)
    if(NOT result EQUAL 0)
        message(FATAL_ERROR "patch failed (${result}): ${PATCH}")
    endif()
    return()
endif()
execute_process(COMMAND patch -p1 -R --force --dry-run -s -i ${PATCH} RESULT_VARIABLE applied OUTPUT_QUIET ERROR_QUIET)
if(NOT applied EQUAL 0)
    message(FATAL_ERROR "patch neither applies nor is already applied: ${PATCH}")
endif()
