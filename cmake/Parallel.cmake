# SPDX-License-Identifier: MPL-2.0
find_package(Threads REQUIRED)
add_library(anima_parallel STATIC src/batch.cpp)
add_library(anima::parallel ALIAS anima_parallel)
set_target_properties(anima_parallel PROPERTIES EXPORT_NAME parallel POSITION_INDEPENDENT_CODE ON)
target_link_libraries(anima_parallel PUBLIC anima::anima Threads::Threads)
