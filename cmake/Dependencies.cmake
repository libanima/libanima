# SPDX-License-Identifier: MPL-2.0
# See LICENSE in the libanima source distribution.

# Pinned dependencies may be supplied offline via standard FetchContent overrides
# (FETCHCONTENT_SOURCE_DIR_EIGEN/GLFW/IMGUI) or a local .deps/<name> directory.
function(anima_source name url hash)
  string(TOUPPER "${name}" upper)
  if(NOT FETCHCONTENT_SOURCE_DIR_${upper} AND EXISTS "${PROJECT_SOURCE_DIR}/.deps/${name}")
    set(FETCHCONTENT_SOURCE_DIR_${upper} "${PROJECT_SOURCE_DIR}/.deps/${name}" CACHE PATH "Offline ${name} source")
  endif()
  if(NOT ANIMA_FETCH_DEPENDENCIES AND NOT FETCHCONTENT_SOURCE_DIR_${upper})
    message(FATAL_ERROR "Missing ${name}. Provide FETCHCONTENT_SOURCE_DIR_${upper} or enable ANIMA_FETCH_DEPENDENCIES.")
  endif()
  if(name STREQUAL "eigen" OR name STREQUAL "imgui" OR name STREQUAL "cgltf" OR name STREQUAL "stb" OR name STREQUAL "json" OR name STREQUAL "ufbx" OR name STREQUAL "opensubdiv")
    FetchContent_Declare(${name} URL "${url}" URL_HASH "SHA256=${hash}" SOURCE_SUBDIR __anima_download_only)
  else()
    FetchContent_Declare(${name} URL "${url}" URL_HASH "SHA256=${hash}")
  endif()
endfunction()

function(anima_eigen)
  find_package(Eigen3 3.4 QUIET NO_MODULE)
  if(NOT TARGET Eigen3::Eigen)
    anima_source(eigen "https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz" "8586084f71f9bde545ee7fa6d00288b264a2b7ac3607b974e54d13e7162c1c72")
    FetchContent_MakeAvailable(eigen)
    # Eigen is header-only. Avoid configuring its tests or modifying a host
    # project's BUILD_TESTING, compiler flags, or package registry.
    add_library(anima_eigen INTERFACE)
    add_library(Eigen3::Eigen ALIAS anima_eigen)
    target_include_directories(anima_eigen SYSTEM INTERFACE $<BUILD_INTERFACE:${eigen_SOURCE_DIR}> $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/eigen3>)
    set_target_properties(anima_eigen PROPERTIES EXPORT_NAME Eigen)
    install(TARGETS anima_eigen EXPORT animaEigenTargets)
    install(EXPORT animaEigenTargets FILE Eigen3Targets.cmake NAMESPACE Eigen3:: DESTINATION ${CMAKE_INSTALL_DATADIR}/eigen3/cmake)
    install(DIRECTORY "${eigen_SOURCE_DIR}/Eigen" DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/eigen3)
    install(FILES "${eigen_SOURCE_DIR}/COPYING.MPL2" DESTINATION ${CMAKE_INSTALL_DATADIR}/libanima/licenses RENAME Eigen-COPYING.MPL2)
    configure_package_config_file("${PROJECT_SOURCE_DIR}/cmake/Eigen3Config.cmake.in" "${PROJECT_BINARY_DIR}/Eigen3Config.cmake" INSTALL_DESTINATION ${CMAKE_INSTALL_DATADIR}/eigen3/cmake)
    write_basic_package_version_file("${PROJECT_BINARY_DIR}/Eigen3ConfigVersion.cmake" VERSION 3.4.0 COMPATIBILITY SameMajorVersion)
    install(FILES "${PROJECT_BINARY_DIR}/Eigen3Config.cmake" "${PROJECT_BINARY_DIR}/Eigen3ConfigVersion.cmake" DESTINATION ${CMAKE_INSTALL_DATADIR}/eigen3/cmake)
  endif()
endfunction()
