# Resolve the pinned llama.cpp oracle libraries for the current oracle build directory.
# Cache entries and parent-scope normal variables are cleared first so repeated calls in one
# configure and reconfigures that change STRATA_ORACLE_BUILD_DIR cannot keep previous libraries.
function(strata_find_oracle_libraries oracle_build_dir prefix)
  foreach(component IN ITEMS ggml ggml-base ggml-cpu ggml-cuda)
    string(REPLACE "-" "_" variable "${prefix}_${component}")
    unset(${variable})
    unset(${variable} CACHE)
    unset(${variable} PARENT_SCOPE)
    find_library(${variable} NAMES ${component} PATHS
      "${oracle_build_dir}/ggml/src" "${oracle_build_dir}/ggml/src/${component}"
      "${oracle_build_dir}/bin" NO_DEFAULT_PATH REQUIRED)
    set(${variable} "${${variable}}" PARENT_SCOPE)
  endforeach()
endfunction()
