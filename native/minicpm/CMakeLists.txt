cmake_minimum_required(VERSION 3.24)
project(freefall-minicpm LANGUAGES C CXX)

include(FetchContent)
find_program(PATCH_EXECUTABLE patch REQUIRED)
set(LLAMA_BUILD_COMMON ON CACHE BOOL "")
set(LLAMA_BUILD_TOOLS ON CACHE BOOL "")
set(LLAMA_BUILD_UI OFF CACHE BOOL "")
set(LLAMA_OPENSSL OFF CACHE BOOL "")
set(BUILD_SHARED_LIBS OFF CACHE BOOL "")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS portability.patch vision-cache.patch)
file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/portability.patch" PORTABILITY_HASH)
file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/vision-cache.patch" VISION_HASH)
string(SHA256 PATCH_HASH "${PORTABILITY_HASH}${VISION_HASH}")
FetchContent_Declare(omni_engine
    SOURCE_DIR "${FETCHCONTENT_BASE_DIR}/omni-${PATCH_HASH}"
    URL https://codeload.github.com/OpenBMB/llama.cpp-omni/tar.gz/a64932ec615e1463158129feaf2f0752d0c07a2e
    URL_HASH SHA256=67ec8aa59fbdf96cd016f44accb2074ddc3194d813ff1b4731a4dc06ab9655de
    PATCH_COMMAND "${PATCH_EXECUTABLE}" -N -p1 --batch -i "${CMAKE_CURRENT_SOURCE_DIR}/portability.patch"
    COMMAND "${PATCH_EXECUTABLE}" -N -p1 --batch -F0 -i "${CMAKE_CURRENT_SOURCE_DIR}/vision-cache.patch")
FetchContent_MakeAvailable(omni_engine)

find_package(Threads REQUIRED)
add_executable(freefall-omni omni_live.cpp)
target_compile_features(freefall-omni PRIVATE cxx_std_17)
target_link_libraries(freefall-omni PRIVATE omni Threads::Threads)
target_include_directories(freefall-omni PRIVATE "${omni_engine_SOURCE_DIR}/vendor")
install(TARGETS freefall-omni RUNTIME DESTINATION bin)
