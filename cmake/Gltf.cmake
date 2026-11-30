# SPDX-License-Identifier: MPL-2.0
# See LICENSE in the libanima source distribution.

anima_source(cgltf "https://codeload.github.com/jkuhlmann/cgltf/tar.gz/refs/tags/v1.15" "84e352092e5cd6aab7f66de62ddb66beb5e6f18d412ca9d12950d7a55bfef25a")
anima_source(stb "https://codeload.github.com/nothings/stb/tar.gz/9600522de53973336fa033a289858a4354cbb04c" "8546b1281cf61e4b5229e9eb05055d765f1b076f6ba03aab377df09a20fb613b")
FetchContent_MakeAvailable(cgltf stb)
include(${CMAKE_CURRENT_LIST_DIR}/Json.cmake)
add_library(anima_gltf STATIC src/gltf.cpp src/gltf_export.cpp)
add_library(anima::gltf ALIAS anima_gltf)
set_target_properties(anima_gltf PROPERTIES EXPORT_NAME gltf POSITION_INDEPENDENT_CODE ON)
target_include_directories(anima_gltf SYSTEM PRIVATE ${cgltf_SOURCE_DIR} ${stb_SOURCE_DIR})
target_link_libraries(anima_gltf PUBLIC anima::anima PRIVATE anima_json)
install(FILES ${cgltf_SOURCE_DIR}/LICENSE DESTINATION ${CMAKE_INSTALL_DATADIR}/libanima/licenses RENAME cgltf-LICENSE)
install(FILES ${stb_SOURCE_DIR}/LICENSE DESTINATION ${CMAKE_INSTALL_DATADIR}/libanima/licenses RENAME stb-LICENSE)
