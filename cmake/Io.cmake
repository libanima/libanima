# SPDX-License-Identifier: MPL-2.0
# See LICENSE in the libanima source distribution.

include(${CMAKE_CURRENT_LIST_DIR}/Json.cmake)
find_package(ZLIB REQUIRED)
add_library(anima_io STATIC src/array_io.cpp src/json_io.cpp src/retarget_profile_io.cpp src/compression_io.cpp src/mapped_motion.cpp src/image_io.cpp)
add_library(anima::io ALIAS anima_io)
target_sources(anima_io PRIVATE src/parameter_io.cpp)
target_sources(anima_io PRIVATE src/method_io.cpp)
target_sources(anima_io PRIVATE src/motion_input_io.cpp)
set_target_properties(anima_io PROPERTIES EXPORT_NAME io POSITION_INDEPENDENT_CODE ON)
target_link_libraries(anima_io PUBLIC anima::anima anima_json PRIVATE ZLIB::ZLIB)
