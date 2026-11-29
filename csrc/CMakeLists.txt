cmake_minimum_required(VERSION 3.20)
project(lmc VERSION 0.1.0 LANGUAGES C CXX)

# Reproducible builds (T1.4, R5): the same sources, compiler and flags give byte-identical
# binaries, whatever the build directory or time of day.
#   - fixed language standards, no compiler extensions
#   - no fast-math and no FMA contraction: floating-point results must not depend on the
#     optimiser, because the encoder and decoder must compute identical probabilities
#   - build paths stripped from the binaries (-ffile-prefix-map), no __DATE__/__TIME__
#   - fixed build type when none is given

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
set(CMAKE_C_FLAGS_RELEASE "-O2")
set(CMAKE_CXX_FLAGS_RELEASE "-O2")

if(NOT CMAKE_C_COMPILER_ID MATCHES "Clang|GNU")
  message(FATAL_ERROR "lmc is built with Clang or GCC only (got ${CMAKE_C_COMPILER_ID})")
endif()

set(LMC_FLAGS
  -Wall -Wextra -Werror
  -Wdate-time
  -fno-fast-math
  -ffp-contract=off
  -fno-ident
  "-ffile-prefix-map=${CMAKE_SOURCE_DIR}=csrc"
  "-ffile-prefix-map=${CMAKE_BINARY_DIR}=build")
if(CMAKE_C_COMPILER_ID STREQUAL "GNU")
  list(APPEND LMC_FLAGS -frounding-math)
endif()
add_compile_options(${LMC_FLAGS})

add_executable(lmc src/main.c)
target_compile_definitions(lmc PRIVATE LMC_VERSION="${PROJECT_VERSION}")

# Range coder for the Python codec (loaded with ctypes by lmc/native.py): bit-exact with
# lmc/coder.py, batched over streams.
add_library(lmccoder SHARED src/coder_capi.cpp)
set_target_properties(lmccoder PROPERTIES CXX_VISIBILITY_PRESET hidden)

add_executable(test_rangecoder tests/test_rangecoder.cpp)
target_include_directories(test_rangecoder PRIVATE src)

enable_testing()
add_test(NAME rangecoder COMMAND test_rangecoder)
add_test(NAME version COMMAND lmc --version)
set_tests_properties(version PROPERTIES PASS_REGULAR_EXPRESSION "^lmc ${PROJECT_VERSION}")
add_test(NAME reproducible
         COMMAND ${CMAKE_COMMAND} -DSOURCE=${CMAKE_SOURCE_DIR} -DC=${CMAKE_C_COMPILER} -DCXX=${CMAKE_CXX_COMPILER}
                 -DWORK=${CMAKE_BINARY_DIR}/repro -P ${CMAKE_SOURCE_DIR}/tests/reproducible.cmake)
