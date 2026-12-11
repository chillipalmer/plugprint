cmake_minimum_required(VERSION 3.25.0)

# The plugin host worker and the self-test plugin.
#
# The SDK is not stored in this repository. Pass -DVST3_SDK_DIR=<checkout>
# to use a local copy, or leave it unset to fetch the pinned release below.
# Build:
#   cmake -S host -B host/build -DCMAKE_BUILD_TYPE=Release
#   cmake --build host/build -j

set(PLUGPRINT_SDK_REPO "https://github.com/steinbergmedia/vst3sdk.git")
set(PLUGPRINT_SDK_TAG "v3.8.1_build_84")

# Nothing from the SDK build may touch the machine outside the build tree, run
# network tools, or build the examples.
set(SMTG_ENABLE_VST3_PLUGIN_EXAMPLES OFF CACHE BOOL "" FORCE)
set(SMTG_ENABLE_VST3_HOSTING_EXAMPLES OFF CACHE BOOL "" FORCE)
set(SMTG_ENABLE_VSTGUI_SUPPORT OFF CACHE BOOL "" FORCE)
set(SMTG_ADD_VST3_UTILITIES OFF CACHE BOOL "" FORCE)
set(SMTG_CREATE_PLUGIN_LINK OFF CACHE BOOL "" FORCE)
set(SMTG_RUN_VST_VALIDATOR OFF CACHE BOOL "" FORCE)
set(SMTG_CREATE_MODULE_INFO OFF CACHE BOOL "" FORCE)
set(SMTG_ENABLE_AUV2_BUILDS OFF CACHE BOOL "" FORCE)
set(SMTG_BUILD_UNIVERSAL_BINARY OFF CACHE BOOL "" FORCE)

if(NOT VST3_SDK_DIR)
    include(FetchContent)
    FetchContent_Declare(vst3sdk
        GIT_REPOSITORY ${PLUGPRINT_SDK_REPO}
        GIT_TAG ${PLUGPRINT_SDK_TAG}
        GIT_SHALLOW TRUE
        GIT_SUBMODULES base cmake pluginterfaces public.sdk
    )
    FetchContent_GetProperties(vst3sdk)
    if(NOT vst3sdk_POPULATED)
        FetchContent_Populate(vst3sdk)
    endif()
    set(VST3_SDK_DIR ${vst3sdk_SOURCE_DIR})
endif()

# On a Mac with only the Command Line Tools (no Xcode app), `xcodebuild`
# fails and the SDK's platform check stops. The check only needs a version
# number, so give it one; the compilers and macOS SDK come from the tools.
if(APPLE AND NOT CMAKE_GENERATOR STREQUAL "Xcode" AND NOT DEFINED ENV{XCODE_VERSION})
    execute_process(COMMAND xcodebuild -version RESULT_VARIABLE plugprint_xcodebuild_rc
                    OUTPUT_QUIET ERROR_QUIET)
    if(NOT plugprint_xcodebuild_rc EQUAL 0)
        set(ENV{XCODE_VERSION} "16.0")
        set(XCODE_VERSION "16.0")
        message(STATUS "No Xcode app found; building with the Command Line Tools")
    endif()
endif()

list(APPEND CMAKE_MODULE_PATH "${VST3_SDK_DIR}/cmake/modules")
include(SMTG_VST3_SDK)

project(plugprint_host VERSION 1.0.0 LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

smtg_setup_platform_toolset()
smtg_setup_symbol_visibility()

set(SDK_ROOT "${VST3_SDK_DIR}")
set(public_sdk_SOURCE_DIR ${SDK_ROOT}/public.sdk)
set(pluginterfaces_SOURCE_DIR ${SDK_ROOT}/pluginterfaces)
include_directories(${SDK_ROOT})
set(SDK_IDE_LIBS_FOLDER FOLDER "Libraries")
smtg_create_lib_base_target()
smtg_create_pluginterfaces_target()
smtg_create_public_sdk_common_target()
smtg_create_public_sdk_target()
smtg_create_public_sdk_hosting_target()

# ---------------------------------------------------------------- worker

set(worker_sources
    src/worker.cpp
    ${SDK_ROOT}/public.sdk/source/vst/hosting/plugprovider.cpp
    ${SDK_ROOT}/public.sdk/source/common/memorystream.cpp
)
if(SMTG_MAC)
    list(APPEND worker_sources ${SDK_ROOT}/public.sdk/source/vst/hosting/module_mac.mm)
    set_source_files_properties(${SDK_ROOT}/public.sdk/source/vst/hosting/module_mac.mm
        PROPERTIES COMPILE_FLAGS "-fobjc-arc")
elseif(SMTG_LINUX)
    list(APPEND worker_sources ${SDK_ROOT}/public.sdk/source/vst/hosting/module_linux.cpp)
elseif(SMTG_WIN)
    list(APPEND worker_sources ${SDK_ROOT}/public.sdk/source/vst/hosting/module_win32.cpp)
endif()

add_executable(plugprint-host ${worker_sources})
target_link_libraries(plugprint-host PRIVATE sdk_hosting)
if(SMTG_MAC)
    target_link_libraries(plugprint-host PRIVATE "-framework CoreFoundation" "-framework Foundation")
elseif(SMTG_LINUX)
    target_link_libraries(plugprint-host PRIVATE ${CMAKE_DL_LIBS} pthread stdc++fs)
endif()
set_target_properties(plugprint-host PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

# ---------------------------------------------------------------- self-test plugin

smtg_add_vst3plugin(plugprint-selftest
    selftest/selftest.cpp
    selftest/b06_fir.h
)
target_link_libraries(plugprint-selftest PRIVATE sdk)

# Tell the tests where the bundle landed, without them naming the layout.
get_target_property(PLUGPRINT_SELFTEST_PATH plugprint-selftest SMTG_PLUGIN_PACKAGE_PATH)
file(GENERATE OUTPUT ${CMAKE_BINARY_DIR}/selftest_bundle.txt CONTENT "${PLUGPRINT_SELFTEST_PATH}\n")
