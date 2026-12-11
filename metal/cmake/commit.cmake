# commit.cmake - writes OUT (commit.h: ABYSS_COMMIT, the source tree's commit, "-dirty" with uncommitted changes to
# tracked files) only when its text changes, so that a build without a new commit compiles nothing again.
# cmake -DSRC=<the repository> -DOUT=<commit.h> -P commit.cmake
execute_process(COMMAND git -C ${SRC} rev-parse --short=7 HEAD
                OUTPUT_VARIABLE c OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET RESULT_VARIABLE r)
if(NOT r EQUAL 0 OR c STREQUAL "")
  set(c "unknown")
else()
  execute_process(COMMAND git -C ${SRC} status --porcelain --untracked-files=no
                  OUTPUT_VARIABLE d OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
  if(NOT d STREQUAL "")
    set(c "${c}-dirty")
  endif()
endif()
set(text "#define ABYSS_COMMIT \"${c}\"\n")
if(EXISTS ${OUT})
  file(READ ${OUT} old)
else()
  set(old "")
endif()
if(NOT old STREQUAL text)
  file(WRITE ${OUT} "${text}")
endif()
