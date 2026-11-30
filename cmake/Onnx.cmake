# SPDX-License-Identifier: MPL-2.0
# See LICENSE in the libanima source distribution.

if(NOT ANIMA_BUILD_IO)
  message(FATAL_ERROR "ANIMA_BUILD_ONNX requires ANIMA_BUILD_IO for typed arrays and model contracts.")
endif()
if(NOT ONNXRuntime_ROOT AND EXISTS "${PROJECT_SOURCE_DIR}/.deps/onnxruntime")
  set(ONNXRuntime_ROOT "${PROJECT_SOURCE_DIR}/.deps/onnxruntime" CACHE PATH "ONNX Runtime C++ distribution")
endif()
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_LIST_DIR}")
find_package(ONNXRuntime REQUIRED)
add_library(anima_onnx STATIC src/inference.cpp src/phase_inference.cpp)
add_library(anima::onnx ALIAS anima_onnx)
set_target_properties(anima_onnx PROPERTIES EXPORT_NAME onnx POSITION_INDEPENDENT_CODE ON)
target_link_libraries(anima_onnx PUBLIC anima::io PRIVATE ONNXRuntime::ONNXRuntime)
install(FILES ${CMAKE_CURRENT_LIST_DIR}/FindONNXRuntime.cmake DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/anima)
