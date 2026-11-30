# SPDX-License-Identifier: MPL-2.0
# See LICENSE in the libanima source distribution.

include_guard(GLOBAL)
anima_source(json "https://codeload.github.com/nlohmann/json/tar.gz/refs/tags/v3.12.0" "4b92eb0c06d10683f7447ce9406cb97cd4b453be18d7279320f7b2f025c10187")
FetchContent_MakeAvailable(json)
add_library(anima_json INTERFACE)
set_target_properties(anima_json PROPERTIES EXPORT_NAME json)
target_include_directories(anima_json SYSTEM INTERFACE $<BUILD_INTERFACE:${json_SOURCE_DIR}/single_include> $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
install(DIRECTORY ${json_SOURCE_DIR}/single_include/nlohmann DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(FILES ${json_SOURCE_DIR}/LICENSE.MIT DESTINATION ${CMAKE_INSTALL_DATADIR}/libanima/licenses RENAME json-LICENSE.MIT)
