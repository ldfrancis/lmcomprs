# Build the project twice, in two different directories, and require byte-identical
# binaries (R5, T1.4). Run by ctest; inputs: SOURCE, C, CXX, WORK.

file(REMOVE_RECURSE "${WORK}")
foreach(dir a b_other_path)
  execute_process(
    COMMAND ${CMAKE_COMMAND} -S "${SOURCE}" -B "${WORK}/${dir}" -DCMAKE_BUILD_TYPE=Release
            -DCMAKE_C_COMPILER=${C} -DCMAKE_CXX_COMPILER=${CXX}
    RESULT_VARIABLE rc OUTPUT_QUIET)
  if(rc)
    message(FATAL_ERROR "configure failed in ${dir}")
  endif()
  execute_process(COMMAND ${CMAKE_COMMAND} --build "${WORK}/${dir}" --target lmc lmccoder RESULT_VARIABLE rc OUTPUT_QUIET)
  if(rc)
    message(FATAL_ERROR "build failed in ${dir}")
  endif()
endforeach()

file(GLOB libs RELATIVE "${WORK}/a" "${WORK}/a/*lmccoder*")
foreach(f lmc ${libs})
  file(SHA256 "${WORK}/a/${f}" ha)
  file(SHA256 "${WORK}/b_other_path/${f}" hb)
  if(NOT ha STREQUAL hb)
    message(FATAL_ERROR "${f}: builds differ: ${ha} vs ${hb}")
  endif()
  message(STATUS "${f} reproducible: ${ha}")
endforeach()
file(REMOVE_RECURSE "${WORK}")
