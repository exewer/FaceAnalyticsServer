# ==============================================================================
# Face Analytics Server
# ==============================================================================
cmake_minimum_required(VERSION 3.15)
project(FaceAnalyticsServer CXX C)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ---- dependencies (edit paths for your machine) ----
set(OpenCV_DIR      "D:/OpenCV/opencv/build"                         CACHE PATH "OpenCV build dir")
set(ONNXRUNTIME_DIR "D:/onnxruntime/onnxruntime-win-x64-1.27.0"      CACHE PATH "ONNX Runtime root")

find_package(OpenCV REQUIRED)

find_library(ONNXRUNTIME_LIB
    NAMES onnxruntime
    PATHS "${ONNXRUNTIME_DIR}/lib"
    NO_DEFAULT_PATH
    REQUIRED
)

# ---- SQLite amalgamation ----
add_library(sqlite3_amalgamation STATIC third_party/sqlite/sqlite3.c)
target_include_directories(sqlite3_amalgamation PUBLIC third_party/sqlite)
target_compile_definitions(sqlite3_amalgamation PUBLIC SQLITE_THREADSAFE=1)

# ---- exe ----
add_executable(FaceAnalyticsServer src/main.cpp)

target_include_directories(FaceAnalyticsServer PRIVATE
    ${CMAKE_SOURCE_DIR}/src
    ${CMAKE_SOURCE_DIR}/third_party/httplib
    ${CMAKE_SOURCE_DIR}/third_party/sqlite
    ${OpenCV_INCLUDE_DIRS}
    "${ONNXRUNTIME_DIR}/include"
)

target_link_libraries(FaceAnalyticsServer PRIVATE
    ${OpenCV_LIBS}
    ${ONNXRUNTIME_LIB}
    sqlite3_amalgamation
)

if(WIN32)
    target_link_libraries(FaceAnalyticsServer PRIVATE ws2_32)
endif()

if(UNIX AND NOT APPLE)
    target_link_libraries(FaceAnalyticsServer PRIVATE pthread dl)
endif()

# ---- copy DLLs next to exe (Windows) ----
if(WIN32)
    add_custom_command(TARGET FaceAnalyticsServer POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${ONNXRUNTIME_DIR}/lib/onnxruntime.dll"
            $<TARGET_FILE_DIR:FaceAnalyticsServer>
        COMMENT "Copy onnxruntime.dll next to exe"
    )

    file(GLOB OPENCV_WORLD_DLLS
        "${OpenCV_DIR}/../bin/opencv_world*.dll"
        "${OpenCV_DIR}/bin/opencv_world*.dll"
        "${OpenCV_DIR}/x64/vc16/bin/opencv_world*.dll"
        "${OpenCV_DIR}/x64/vc15/bin/opencv_world*.dll"
        "${OpenCV_DIR}/x64/vc17/bin/opencv_world*.dll"
    )
    if(OPENCV_WORLD_DLLS)
        list(GET OPENCV_WORLD_DLLS 0 OPENCV_WORLD_DLL)
        add_custom_command(TARGET FaceAnalyticsServer POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${OPENCV_WORLD_DLL}"
                $<TARGET_FILE_DIR:FaceAnalyticsServer>
            COMMENT "Copy OpenCV world DLL next to exe"
        )
        message(STATUS "OpenCV DLL: ${OPENCV_WORLD_DLL}")
    else()
        message(WARNING "opencv_world*.dll not found — copy it manually next to the exe")
    endif()
endif()

install(TARGETS FaceAnalyticsServer RUNTIME DESTINATION bin)
if(WIN32)
    install(FILES "${ONNXRUNTIME_DIR}/lib/onnxruntime.dll" DESTINATION bin)
endif()

message(STATUS "OpenCV version:   ${OpenCV_VERSION}")
message(STATUS "ONNX Runtime:     ${ONNXRUNTIME_DIR}")
message(STATUS "httplib:          ${CMAKE_SOURCE_DIR}/third_party/httplib")
