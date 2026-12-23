cmake_minimum_required(VERSION 3.25)
project(parrocha VERSION 0.1.11 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(PARROCHA_SANITIZE "Build with AddressSanitizer + UBSan" OFF)

add_compile_options(-Wall -Wextra -Wno-unused-parameter -fno-exceptions -fno-rtti)
# Code generation per architecture. Arithmetic is identical on every target (no FP contraction; SIMD kernels do
# the scalar operations in the same order); only libm calls (pow, exp, atan2...) may differ in the last bit
# between C libraries.
#   x86-64: -march=x86-64-v3 (AVX2, FMA, BMI2: Haswell 2013+ / Zen) plus hand-written AVX2 kernels.
#   ARM64 : NEON is baseline; clang auto-vectorizes the kernels (written branch-free for that). On Apple
#           -mcpu=apple-m1 (the M1 is the oldest Apple Silicon, so the binary runs on all of them).
#   PARROCHA_NATIVE  : tune for the build machine (-march=native / -mcpu=native).
#   PARROCHA_PORTABLE: baseline ISA only; on x86-64 this compiles the very code paths an ARM64 build uses.
option(PARROCHA_NATIVE "Tune for the build machine" OFF)
option(PARROCHA_PORTABLE "Baseline ISA only (no AVX2 kernels)" OFF)
set(PARROCHA_ARCH generic)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
  set(PARROCHA_ARCH x86_64)
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|aarch64|ARM64)$" OR CMAKE_OSX_ARCHITECTURES STREQUAL "arm64")
  set(PARROCHA_ARCH arm64)
endif()
if(CMAKE_BUILD_TYPE STREQUAL "Release")
  add_compile_options(-O3 -ffp-contract=off -fno-trapping-math -fno-math-errno)
  if(PARROCHA_PORTABLE)
  elseif(PARROCHA_NATIVE AND PARROCHA_ARCH STREQUAL "x86_64")
    add_compile_options(-march=native)
  elseif(PARROCHA_NATIVE)
    add_compile_options(-mcpu=native)
  elseif(PARROCHA_ARCH STREQUAL "x86_64")
    add_compile_options(-march=x86-64-v3)
  elseif(PARROCHA_ARCH STREQUAL "arm64" AND APPLE)
    add_compile_options(-mcpu=apple-m1)
  endif()
endif()
if(PARROCHA_ARCH STREQUAL "arm64" AND NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  message(WARNING "parrocha on ARM64 is tuned for clang: GCC leaves the type 4 function kernels scalar.")
endif()
message(STATUS "parrocha: ${PARROCHA_ARCH}, ${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}, ${CMAKE_BUILD_TYPE}")
if(PARROCHA_SANITIZE)
  add_compile_options(-fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -g -O1)
  add_link_options(-fsanitize=address,undefined)
endif()

add_library(parrocha_core STATIC
  src/base/base.cpp
  src/syntax/object.cpp
  src/syntax/lexer.cpp
  src/filter/inflate.cpp
  src/filter/ccitt.cpp
  src/filter/dct.cpp
  src/filter/jpx.cpp
  src/filter/jbig2.cpp
  src/doc/document.cpp
  src/doc/crypt.cpp
  src/api/render.cpp
  src/content/interp.cpp
  src/render/raster.cpp
  src/render/needles.cpp
  src/func/type4.cpp
  src/func/pscalc.cpp
  src/func/a64.cpp
    src/font/type1.cpp
  src/font/sfnt.cpp
)
target_compile_definitions(parrocha_core PUBLIC PARROCHA_VERSION="${PROJECT_VERSION}")

# Fonts for the 14 standard PDF fonts when a file does not embed them: the URW base-35 clones (Type 1 + AFM).
# PARROCHA_FETCH_FONTS downloads Artifex's release (AGPL-3.0 with a font exception: rendering documents with them
# places no obligation on the documents). PARROCHA_FONT_DIR points at an existing copy.
option(PARROCHA_FETCH_FONTS "Download the URW base-35 fonts at configure time" OFF)
set(PARROCHA_FONT_DIR "" CACHE PATH "Directory with the URW base-35 .t1/.afm files")
if(PARROCHA_FETCH_FONTS AND NOT PARROCHA_FONT_DIR)
  include(FetchContent)
  FetchContent_Declare(urw_base35
    URL https://github.com/ArtifexSoftware/urw-base35-fonts/archive/refs/tags/20200910.tar.gz
    URL_HASH SHA256=e0d9b7f11885fdfdc4987f06b2aa0565ad2a4af52b22e5ebf79e1a98abd0ae2f)
  FetchContent_MakeAvailable(urw_base35)
  set(PARROCHA_FONT_DIR "${urw_base35_SOURCE_DIR}/fonts")
endif()
if(PARROCHA_FONT_DIR)
  target_compile_definitions(parrocha_core PRIVATE PARROCHA_FONT_DIR="${PARROCHA_FONT_DIR}")
endif()
find_package(Threads REQUIRED)
target_link_libraries(parrocha_core PUBLIC Threads::Threads)

target_include_directories(parrocha_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
add_library(parrocha::parrocha ALIAS parrocha_core)

# The command-line renderer and the unit tests; off when parrocha is pulled in by another project
# (FetchContent / add_subdirectory), which only needs the library target parrocha::parrocha.
option(PARROCHA_BUILD_TOOLS "Build the parrocha executable and the unit tests" ${PROJECT_IS_TOP_LEVEL})
if(PARROCHA_BUILD_TOOLS)
  add_executable(parrocha adapter/arena.cpp)
  target_link_libraries(parrocha PRIVATE parrocha_core)
  add_executable(parrocha_tests tests/tests.cpp)
  target_link_libraries(parrocha_tests PRIVATE parrocha_core)
endif()
