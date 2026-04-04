cmake_minimum_required(VERSION 3.10)
project(rtsp_decode_bench LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenCV REQUIRED COMPONENTS core videoio)

add_executable(rtsp_decode_bench rtsp_decode_bench.cpp)
target_link_libraries(rtsp_decode_bench PRIVATE
    ${OpenCV_LIBS}
    pthread
)

target_include_directories(rtsp_decode_bench PRIVATE
    ${OpenCV_INCLUDE_DIRS}
)
