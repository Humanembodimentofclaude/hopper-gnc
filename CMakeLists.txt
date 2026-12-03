cmake_minimum_required(VERSION 3.20)
project(hopper_gnc LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

function(hg_target_options tgt)
    target_include_directories(${tgt} PRIVATE "${CMAKE_SOURCE_DIR}/src")
    target_compile_options(${tgt} PRIVATE -O3 -march=native -Wall -Wextra -Wpedantic)
    if(MINGW)
        target_compile_options(${tgt} PRIVATE -Wa,-muse-unaligned-vector-move)
    endif()
endfunction()

add_executable(gnc_validation src/bench/gnc_validation.cpp)
hg_target_options(gnc_validation)

enable_testing()
add_test(NAME gnc_validation COMMAND gnc_validation all)

if(EXISTS "${CMAKE_SOURCE_DIR}/src/bench/monte_carlo.cpp")
    add_executable(monte_carlo src/bench/monte_carlo.cpp)
    hg_target_options(monte_carlo)
    find_package(Threads REQUIRED)
    target_link_libraries(monte_carlo PRIVATE Threads::Threads)
    if(MINGW)
        target_link_options(monte_carlo PRIVATE
            -static -static-libgcc -static-libstdc++
            -Wl,--whole-archive -lpthread -Wl,--no-whole-archive)
    endif()
endif()

if(EXISTS "${CMAKE_SOURCE_DIR}/src/main.cpp")
    include(FetchContent)
    if(EXISTS "C:/Users/Rishith/nbody/build/_deps/raylib-src")
        set(FETCHCONTENT_SOURCE_DIR_RAYLIB "C:/Users/Rishith/nbody/build/_deps/raylib-src" CACHE PATH "" FORCE)
    endif()
    FetchContent_Declare(
        raylib
        GIT_REPOSITORY https://github.com/raysan5/raylib.git
        GIT_TAG 5.5
        GIT_SHALLOW TRUE
    )
    set(BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
    set(CMAKE_POLICY_VERSION_MINIMUM "3.5" CACHE STRING "" FORCE)
    FetchContent_MakeAvailable(raylib)
    if(TARGET raylib)
        target_compile_options(raylib PRIVATE $<$<C_COMPILER_ID:GNU,Clang>:-w>)
    endif()

    add_executable(hopper_gnc src/main.cpp)
    hg_target_options(hopper_gnc)
    get_target_property(RAYLIB_INC raylib INTERFACE_INCLUDE_DIRECTORIES)
    if(RAYLIB_INC)
        target_include_directories(hopper_gnc SYSTEM PRIVATE ${RAYLIB_INC})
    endif()
    target_link_libraries(hopper_gnc PRIVATE raylib)
    if(WIN32)
        target_link_libraries(hopper_gnc PRIVATE winmm gdi32 opengl32)
    endif()
    if(MINGW)
        target_link_options(hopper_gnc PRIVATE -static -static-libgcc -static-libstdc++)
    endif()
endif()
