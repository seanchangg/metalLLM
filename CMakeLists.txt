cmake_minimum_required(VERSION 3.20)
project(fastml CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3")

if(DEFINED ENV{METAL_CPP_DIR})
    set(METAL_CPP_DIR $ENV{METAL_CPP_DIR})
else()
    set(METAL_CPP_DIR "$ENV{HOME}/.local/include/metal-cpp")
endif()

# Model dims. N_EMBED must reach both main.cpp and the shaders (linear.metal /
# mlp.metal bake it into their matmul2d descriptors), so it is set once here and
# passed to both compilers. Override per-build: cmake -DN_EMBED=256 -DBLOCK_SIZE=128
set(BLOCK_SIZE 256 CACHE STRING "sequence length")
set(N_EMBED 384 CACHE STRING "embedding dim (must be a multiple of 64: N_HEADS = N_EMBED/64)")
set(MAX_ITERS 1000 CACHE STRING "training iterations")

add_executable(metalLLM main.cpp)

target_include_directories(metalLLM PRIVATE ${METAL_CPP_DIR})
target_compile_definitions(metalLLM PRIVATE
        BLOCK_SIZE_CFG=${BLOCK_SIZE}
        N_EMBED_CFG=${N_EMBED}
        MAX_ITERS_CFG=${MAX_ITERS}
)

# Parity test against PyTorch (parity/parity_torch.py). OFF for every benchmark build.
option(PARITY_DUMP "dump weights, gradients and Adam state to PARITY_DIR" OFF)
if(PARITY_DUMP)
    target_compile_definitions(metalLLM PRIVATE PARITY_DUMP)
endif()

target_link_libraries(metalLLM PRIVATE
        "-framework Metal"
        "-framework MetalPerformanceShaders"
        "-framework Foundation"
        "-framework QuartzCore"
)

# ── Compile the .metal shaders into default.metallib at build time ──
# Only the root shaders and level_1_gpt2 go into the metallib. The other
# folders (apple-fb-repro, level_10_deepseekv3) define duplicate kernel
# names, and metallib does not accept two kernels with one name.
file(GLOB METAL_SHADERS
        "${CMAKE_SOURCE_DIR}/*.metal"
        "${CMAKE_SOURCE_DIR}/level_1_gpt2/*.metal"
)
if(METAL_SHADERS)
    set(AIR_FILES "")
    foreach(SHADER ${METAL_SHADERS})
        get_filename_component(SHADER_NAME ${SHADER} NAME_WE)
        set(AIR_FILE "${CMAKE_BINARY_DIR}/${SHADER_NAME}.air")
        add_custom_command(
                OUTPUT ${AIR_FILE}
                COMMAND xcrun -sdk macosx metal -DN_EMBED_CFG=${N_EMBED} -c ${SHADER} -o ${AIR_FILE}
                DEPENDS ${SHADER}
                COMMENT "Compiling Metal shader ${SHADER_NAME}.metal"
        )
        list(APPEND AIR_FILES ${AIR_FILE})
    endforeach()

    set(METALLIB "${CMAKE_BINARY_DIR}/default.metallib")
    add_custom_command(
            OUTPUT ${METALLIB}
            COMMAND xcrun -sdk macosx metallib ${AIR_FILES} -o ${METALLIB}
            DEPENDS ${AIR_FILES}
            COMMENT "Linking default.metallib"
    )
    add_custom_target(metal_shaders DEPENDS ${METALLIB})
    add_dependencies(metalLLM metal_shaders)
endif()
