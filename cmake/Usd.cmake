# SPDX-License-Identifier: MPL-2.0
# OpenUSD remains an explicitly supplied optional SDK. Tested with v26.11.1.
find_package(pxr CONFIG REQUIRED)
anima_source(stb "https://codeload.github.com/nothings/stb/tar.gz/9600522de53973336fa033a289858a4354cbb04c" "8546b1281cf61e4b5229e9eb05055d765f1b076f6ba03aab377df09a20fb613b")
FetchContent_MakeAvailable(stb)
# Use the CPU topology evaluator pinned by this OpenUSD SDK. No graphics backend is needed.
anima_source(opensubdiv "https://codeload.github.com/PixarAnimationStudios/OpenSubdiv/tar.gz/refs/tags/v3_6_1" "e9d99a480d80e999667643747c76eb0138d36c418fc154fd71b4bd65be103d52")
FetchContent_MakeAvailable(opensubdiv)
file(GLOB anima_subdivision_sources CONFIGURE_DEPENDS
  "${opensubdiv_SOURCE_DIR}/opensubdiv/far/*.cpp"
  "${opensubdiv_SOURCE_DIR}/opensubdiv/sdc/*.cpp"
  "${opensubdiv_SOURCE_DIR}/opensubdiv/vtr/*.cpp")
add_library(anima_usd STATIC src/usd.cpp src/usd_export.cpp ${anima_subdivision_sources})
target_include_directories(anima_usd SYSTEM PRIVATE "${opensubdiv_SOURCE_DIR}")
install(FILES "${opensubdiv_SOURCE_DIR}/LICENSE.txt" DESTINATION ${CMAKE_INSTALL_DATADIR}/libanima/licenses RENAME OpenSubdiv-LICENSE.txt)
add_library(anima::usd ALIAS anima_usd)
set_target_properties(anima_usd PROPERTIES EXPORT_NAME usd POSITION_INDEPENDENT_CODE ON)
target_include_directories(anima_usd SYSTEM PRIVATE ${stb_SOURCE_DIR})
target_link_libraries(anima_usd PUBLIC anima::anima PRIVATE usd usdGeom usdSkel usdShade usdUtils ar)
install(FILES ${stb_SOURCE_DIR}/LICENSE DESTINATION ${CMAKE_INSTALL_DATADIR}/libanima/licenses RENAME stb-LICENSE)
