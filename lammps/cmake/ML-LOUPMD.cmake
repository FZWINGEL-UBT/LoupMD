# ML-LOUPMD: MACE models on NVIDIA CUDA or AMD ROCm/HIP GPUs through the LoupMD engine
# (pair styles loupmd and loupmd/kk, run style loupmd).
#
# The package needs LoupMD's C header and shared library:
#   -D LOUPMD_ROOT=<dir>       a directory with include/loupmd.h and libloupmd.so (in <dir>, <dir>/lib, <dir>/lib64,
#                              or <dir>/build/hip/<arch> for ROCm/HIP builds), e.g. a LoupMD checkout after `make`
#                              or `tools/build_hip.sh`
#   -D LOUPMD_GPU=auto|cuda|hip  select GPU backend search preference (auto uses hip when Kokkos_ENABLE_HIP is ON)
#   -D LOUPMD_HIP_ARCH=<tag>   optional HIP build directory under build/hip/ (e.g. gfx90a-gfx942-gfx1100 or gfx942)
# or -D LOUPMD_INCLUDE_DIR=<dir with loupmd.h> -D LOUPMD_LIBRARY=<path to libloupmd.so>
set(LOUPMD_ROOT "" CACHE PATH "Directory of the LoupMD engine (include/loupmd.h, libloupmd.so)")
set(LOUPMD_GPU "auto" CACHE STRING "LoupMD GPU backend preference: auto, cuda, or hip")
set(LOUPMD_HIP_ARCH "" CACHE STRING "Optional LoupMD HIP target folder under build/hip/ (e.g. gfx90a-gfx942-gfx1100)")

string(TOLOWER "${LOUPMD_GPU}" _loupmd_gpu_lower)
if(_loupmd_gpu_lower STREQUAL "hip")
  set(_loupmd_use_hip TRUE)
elseif(_loupmd_gpu_lower STREQUAL "cuda")
  set(_loupmd_use_hip FALSE)
elseif(Kokkos_ENABLE_HIP OR KOKKOS_ENABLE_HIP)
  set(_loupmd_use_hip TRUE)
else()
  set(_loupmd_use_hip FALSE)
endif()

set(_loupmd_lib_suffixes . lib lib64)
if(_loupmd_use_hip)
  set(_loupmd_hip_suffixes)
  if(LOUPMD_HIP_ARCH)
    string(REPLACE "," "-" _loupmd_hip_tag "${LOUPMD_HIP_ARCH}")
    string(REPLACE " " "-" _loupmd_hip_tag "${_loupmd_hip_tag}")
    list(APPEND _loupmd_hip_suffixes "build/hip/${_loupmd_hip_tag}")
  endif()
  list(APPEND _loupmd_hip_suffixes "build/hip/gfx90a-gfx942-gfx1100")
  if(LOUPMD_ROOT AND EXISTS "${LOUPMD_ROOT}/build/hip")
    file(GLOB _loupmd_hip_dirs RELATIVE "${LOUPMD_ROOT}" "${LOUPMD_ROOT}/build/hip/*")
    foreach(_d ${_loupmd_hip_dirs})
      if(IS_DIRECTORY "${LOUPMD_ROOT}/${_d}" AND NOT _d MATCHES "census-|\\-label$")
        list(APPEND _loupmd_hip_suffixes "${_d}")
      endif()
    endforeach()
  endif()
  list(REMOVE_DUPLICATES _loupmd_hip_suffixes)
  set(_loupmd_lib_suffixes ${_loupmd_hip_suffixes} ${_loupmd_lib_suffixes})
endif()

find_path(LOUPMD_INCLUDE_DIR loupmd.h HINTS ${LOUPMD_ROOT} ENV LOUPMD_ROOT PATH_SUFFIXES include NO_DEFAULT_PATH)
find_path(LOUPMD_INCLUDE_DIR loupmd.h)
find_library(LOUPMD_LIBRARY NAMES loupmd HINTS ${LOUPMD_ROOT} ENV LOUPMD_ROOT PATH_SUFFIXES ${_loupmd_lib_suffixes} NO_DEFAULT_PATH)
find_library(LOUPMD_LIBRARY NAMES loupmd)
if(NOT LOUPMD_INCLUDE_DIR OR NOT LOUPMD_LIBRARY)
  message(FATAL_ERROR "ML-LOUPMD: loupmd.h or libloupmd.so not found. Set -D LOUPMD_ROOT=/path/to/LoupMD "
                      "(a directory with include/loupmd.h and libloupmd.so; for ROCm/HIP build with tools/build_hip.sh "
                      "and pass -D LOUPMD_GPU=hip or -D LOUPMD_LIBRARY=/path/to/libloupmd.so), or set "
                      "LOUPMD_INCLUDE_DIR and LOUPMD_LIBRARY.")
endif()
if(_loupmd_use_hip)
  set(_loupmd_backend "hip")
else()
  set(_loupmd_backend "cuda")
endif()
message(STATUS "ML-LOUPMD: header in ${LOUPMD_INCLUDE_DIR}, library ${LOUPMD_LIBRARY} (backend: ${_loupmd_backend})")

target_include_directories(lammps PRIVATE ${LOUPMD_INCLUDE_DIR})
target_link_libraries(lammps PRIVATE ${LOUPMD_LIBRARY})

# libloupmd.so is found at run time from the build tree automatically; keep its directory (and ROCm lib dir for HIP
# builds) for installed binaries too.
get_filename_component(LOUPMD_LIBRARY_DIR ${LOUPMD_LIBRARY} DIRECTORY)
set(_loupmd_rpaths "${LOUPMD_LIBRARY_DIR}")
if(_loupmd_use_hip)
  if(DEFINED ENV{ROCM_PATH} AND EXISTS "$ENV{ROCM_PATH}/lib")
    list(APPEND _loupmd_rpaths "$ENV{ROCM_PATH}/lib")
  elseif(EXISTS "/opt/rocm/lib")
    list(APPEND _loupmd_rpaths "/opt/rocm/lib")
  endif()
endif()
foreach(_tgt lmp lammps)
  if(TARGET ${_tgt})
    set_property(TARGET ${_tgt} APPEND PROPERTY INSTALL_RPATH ${_loupmd_rpaths})
  endif()
endforeach()
