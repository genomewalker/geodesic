find_path(Zstd_INCLUDE_DIR zstd.h
    HINTS ENV CONDA_PREFIX PATH_SUFFIXES include)
find_library(Zstd_LIBRARY zstd
    HINTS ENV CONDA_PREFIX PATH_SUFFIXES lib lib64)
include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(Zstd DEFAULT_MSG Zstd_LIBRARY Zstd_INCLUDE_DIR)
if(Zstd_FOUND)
    set(Zstd_LIBRARIES ${Zstd_LIBRARY})
    set(Zstd_INCLUDE_DIRS ${Zstd_INCLUDE_DIR})
endif()
