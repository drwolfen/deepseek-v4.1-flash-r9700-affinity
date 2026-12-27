cmake_minimum_required(VERSION 3.24)
project(affinity-engine VERSION 6.17.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

add_compile_options(
  $<$<AND:$<CONFIG:Release>,$<COMPILE_LANGUAGE:CXX,HIP>>:-O3>
  $<$<AND:$<CONFIG:Release>,$<COMPILE_LANGUAGE:CXX,HIP>>:-DNDEBUG>
  $<$<AND:$<CONFIG:Release>,$<COMPILE_LANGUAGE:CXX,HIP>>:-g0>
)

# Runtime CPU ISA dispatch selects Scalar/AVX1/AVX2/AVX512/AVX512VBMI per kernel, so the
# baseline binary defaults to AVX1 (`AFF_CPU_ARCH=avx`) for broad x86_64 compatibility without
# sacrificing peak performance on modern hosts. Set `portable` for baseline SSE2 x86_64 or
# `native` for `-march=native`.
set(AFF_CPU_ARCH "avx" CACHE STRING "Baseline CPU ISA: portable (x86-64 SSE2), avx (AVX1), native (-march=native)")
option(AFF_HIP_DISABLE_VOPD "Disable AMDGPU VOPD dual-issue on HIP kernels (for A/B ablation)" OFF)
set_property(CACHE AFF_CPU_ARCH PROPERTY STRINGS portable avx native)

set(AFF_CXX_ARCH_FLAGS "")
set(AFF_RUST_CPU_FLAG "")
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|i.86")
  if(AFF_CPU_ARCH STREQUAL "portable")
    set(AFF_CXX_ARCH_FLAGS -march=x86-64 -mno-avx -mno-avx2 -mno-fma -mno-f16c -mno-avx512f)
    set(AFF_RUST_CPU_FLAG -C target-cpu=x86-64)
  elseif(AFF_CPU_ARCH STREQUAL "avx")
    set(AFF_CXX_ARCH_FLAGS -mavx -mno-avx2 -mno-fma -mno-f16c -mno-avx512f)
    set(AFF_RUST_CPU_FLAG -C target-feature=+avx)
  elseif(AFF_CPU_ARCH STREQUAL "native")
    set(AFF_CXX_ARCH_FLAGS -march=native)
    set(AFF_RUST_CPU_FLAG -C target-cpu=native)
  else()
    message(FATAL_ERROR "Invalid AFF_CPU_ARCH='${AFF_CPU_ARCH}'; expected portable, avx, or native")
  endif()
endif()
foreach(f IN LISTS AFF_CXX_ARCH_FLAGS)
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:${f}>)
endforeach()
message(STATUS "CPU baseline ISA mode: ${AFF_CPU_ARCH}")

# ---- build stamp ------------------------------------------------------------------------------
#
# Provenance only — it is fixed at CONFIGURE time, so it does not move when a source file is edited
# and rebuilt. What actually catches a stale binary is `__DATE__ __TIME__` in src/build_stamp.h,
# which is the compile time of that binary's own translation unit, and the mtime check in
# bench/measure.sh. Do not treat this string as evidence that a binary is current.
execute_process(COMMAND git -c safe.directory=* describe --always --dirty
                WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
                OUTPUT_VARIABLE AFF_GIT_ID OUTPUT_STRIP_TRAILING_WHITESPACE
                ERROR_QUIET)
if(NOT AFF_GIT_ID)
  set(AFF_GIT_ID "nogit")
endif()
add_compile_definitions(AFF_BUILD_ID="${AFF_GIT_ID}")

if(DEFINED AFF_VERSION AND NOT "${AFF_VERSION}" STREQUAL "")
  set(AFF_VERSION_STR "${AFF_VERSION}")
  if(NOT AFF_VERSION_STR MATCHES "^v")
    set(AFF_VERSION_STR "v${AFF_VERSION_STR}")
  endif()
else()
  file(STRINGS "${CMAKE_SOURCE_DIR}/VERSION" AFF_VER_FILE LIMIT_COUNT 1)
  if(AFF_VER_FILE)
    string(STRIP "${AFF_VER_FILE}" AFF_VER_FILE)
    if(AFF_VER_FILE MATCHES "^v")
      set(AFF_VERSION_STR "${AFF_VER_FILE}")
    else()
      set(AFF_VERSION_STR "v${AFF_VER_FILE}")
    endif()
  else()
    set(AFF_VERSION_STR "v6.11.1")
  endif()
endif()

if(DEFINED AFF_GIT_SHA AND NOT "${AFF_GIT_SHA}" STREQUAL "")
  set(AFF_GIT_SHA_STR "${AFF_GIT_SHA}")
else()
  execute_process(COMMAND git -c safe.directory=* rev-parse --short HEAD
                  WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
                  OUTPUT_VARIABLE AFF_GIT_SHA_STR OUTPUT_STRIP_TRAILING_WHITESPACE
                  ERROR_QUIET)
  if(NOT AFF_GIT_SHA_STR)
    set(AFF_GIT_SHA_STR "unknown")
  endif()
endif()

string(TIMESTAMP AFF_BUILD_STAMP_STR "%Y-%m-%dT%H:%M:%SZ" UTC)

add_compile_definitions(
  AFF_VERSION="${AFF_VERSION_STR}"
  AFF_GIT_SHA="${AFF_GIT_SHA_STR}"
  AFF_BUILD_STAMP="${AFF_BUILD_STAMP_STR}"
)

# HIP is optional so the LIBRARY and the tests still build CPU-only on a machine without ROCm. The
# `affinity` binary is not in that set — see the note on its target. Enabled when hipcc is present.
#
# NOTE: a CACHE STRING, not option() — option() coerces its value to a boolean, so "AUTO" would
# silently become OFF and the GPU would never be built.
set(AFF_HIP "AUTO" CACHE STRING "Build the GPU kernels: ON, OFF, or AUTO")
set(AFF_GPU_ARCH "gfx1201" CACHE STRING "GPU architecture to compile for")
find_program(AFF_HIPCC hipcc HINTS /opt/rocm/bin /opt/rocm/llvm/bin)
if(AFF_HIP STREQUAL "AUTO")
  if(AFF_HIPCC)
    set(AFF_HIP ON)
  else()
    set(AFF_HIP OFF)
  endif()
endif()

if(AFF_HIP)
  # CMakeDetermineHIPCompiler looks for the ROCm root via ROCM_PATH / PATH, so a configure run
  # without /opt/rocm/bin on PATH fails outright rather than falling back. Derive it from hipcc.
  get_filename_component(AFF_ROCM_ROOT "${AFF_HIPCC}" DIRECTORY)
  get_filename_component(AFF_ROCM_ROOT "${AFF_ROCM_ROOT}" DIRECTORY)
  # CMakeDetermineHIPCompiler resolves this by running `hipconfig --rocmpath`, which needs ROCm on
  # PATH. Setting it directly means a plain `cmake -S . -B build` works from any shell.
  set(CMAKE_HIP_COMPILER_ROCM_ROOT "${AFF_ROCM_ROOT}" CACHE PATH "" FORCE)
  set(ENV{ROCM_PATH} "${AFF_ROCM_ROOT}")
  # ROCm's clang++ invokes clang-offload-bundler and llvm-objcopy by name. Without ROCm's llvm/bin
  # ahead of the system one, it finds /usr/bin/clang-offload-bundler, which cannot see ROCm's
  # llvm-objcopy, and the compiler test dies with "unable to find 'llvm-objcopy' in path".
  set(ENV{PATH} "${AFF_ROCM_ROOT}/lib/llvm/bin:${AFF_ROCM_ROOT}/bin:$ENV{PATH}")
  enable_language(HIP)
  # One arch, never a generic target: every cross-lane op in src/gpu/ assumes wave32, and the WMMA
  # builtins are the gfx12 spelling. The runtime device filter compares against this exact string,
  # so a card of a different arch is refused rather than handed code objects it cannot run.
  if(NOT AFF_GPU_ARCH MATCHES "^gfx12")
    message(FATAL_ERROR
      "AFF_GPU_ARCH is '${AFF_GPU_ARCH}'. src/gpu/ requires RDNA4 (gfx12xx): wave32 cross-lane "
      "arithmetic and the __builtin_amdgcn_wmma_*_w32_gfx12 intrinsics have no fallback path.")
  endif()
  set(CMAKE_HIP_ARCHITECTURES ${AFF_GPU_ARCH})
  add_compile_definitions(AFF_GPU_ARCH="${AFF_GPU_ARCH}")
  # CMake resolves the HIP compiler to ROCm's clang++ rather than the hipcc wrapper, and plain
  # clang++ does not add ROCm's include/lib paths on its own.
  find_library(AFF_HIP_RT amdhip64 HINTS "${AFF_ROCM_ROOT}/lib")
  # As a -I flag, NOT target_include_directories: CMake classifies ${ROCM}/include as an implicit
  # HIP include directory and strips it from the command line, after which ROCm's own clang++
  # cannot find hip/hip_runtime.h. A raw compile option is not filtered.
  set(AFF_HIP_INC "-I${AFF_ROCM_ROOT}/include")
  # ROCm's clang++ adds `-lamdhip64` implicitly under --hip-link but does not add its own lib dir,
  # so the link fails unless we point the linker at it.
  set(AFF_HIP_LIBDIR "-L${AFF_ROCM_ROOT}/lib")
  message(STATUS "HIP enabled: ${AFF_GPU_ARCH} (rocm at ${AFF_ROCM_ROOT})")
else()
  message(STATUS "HIP disabled (no hipcc found) — CPU-only build")
endif()

# ---- the terminal UI ---------------------------------------------------------------------------
#
# Its own library, and it depends on nothing but libc and POSIX. `aff_format` links it rather than
# absorbing it because ui/log.h is included from engine/ and gpu/ — the informational output of the
# whole engine goes through one sink — and a UI that could reach back into the engine would make
# that a cycle. Nothing here calls HIP, so it builds in the CPU-only configure too.
add_library(aff_ui STATIC
  src/ui/log.cpp
)
target_include_directories(aff_ui PUBLIC src)
target_compile_options(aff_ui PRIVATE -Wall -Wextra -Wno-unused-parameter)

add_library(aff_format STATIC
  src/format/aff_format.cpp
  src/format/aff_writer.cpp
  src/format/aff_reader.cpp
  src/quant/source_dtypes.cpp
  src/quant/blockquant.cpp
  src/quant/imatrix.cpp
  src/engine/expert_kernel.cpp
  src/engine/attention.cpp
  src/engine/ops.cpp
  src/engine/host_pool.cpp
  src/engine/expert_heat.cpp
  src/engine/instrument.cpp
  src/engine/route_trace.cpp
  src/engine/threadpool.cpp
  src/engine/cpu_dispatch.cpp
)
target_include_directories(aff_format PUBLIC src)
find_package(Threads REQUIRED)
target_link_libraries(aff_format PUBLIC Threads::Threads aff_ui)
target_compile_options(aff_format PRIVATE -Wall -Wextra -Wno-unused-parameter)
# Cross-rank/host-device bitwise determinism: never let the compiler fuse multiplies
# differently between build units.
target_compile_options(aff_format PRIVATE -ffp-contract=off)

option(AFF_RUST "Enable Rust workspace staticlib (libaff_rust.a)" ON)
if(AFF_RUST AND EXISTS "${CMAKE_SOURCE_DIR}/Cargo.toml")
  find_program(AFF_CARGO cargo HINTS /usr/bin /root/.cargo/bin $ENV{HOME}/.cargo/bin)
  if(AFF_CARGO)
    string(JOIN " " AFF_RUST_CPU_FLAG_STR ${AFF_RUST_CPU_FLAG})
    set(AFF_RUST_CARGO_LIB "${CMAKE_BINARY_DIR}/rust-target/release/libaff_rust.a")
    set(AFF_RUST_LIB "${CMAKE_BINARY_DIR}/libaff_rust.a")
    file(GLOB_RECURSE AFF_RUST_SOURCES CONFIGURE_DEPENDS
      "${CMAKE_SOURCE_DIR}/Cargo.toml"
      "${CMAKE_SOURCE_DIR}/crates/*/Cargo.toml"
      "${CMAKE_SOURCE_DIR}/crates/*/build.rs"
      "${CMAKE_SOURCE_DIR}/crates/*/src/*.rs"
      "${CMAKE_SOURCE_DIR}/crates/*/src/**/*.rs"
      "${CMAKE_SOURCE_DIR}/src/rust_accel/lib.rs"
    )
    add_custom_command(
      OUTPUT "${AFF_RUST_LIB}"
      COMMAND ${CMAKE_COMMAND} -E env "RUSTFLAGS=${AFF_RUST_CPU_FLAG_STR}"
              "${AFF_CARGO}" build --offline --release
              --manifest-path "${CMAKE_SOURCE_DIR}/Cargo.toml"
              --target-dir "${CMAKE_BINARY_DIR}/rust-target"
              -p aff-ffi
      COMMAND ${CMAKE_COMMAND} -E copy_if_different
              "${AFF_RUST_CARGO_LIB}" "${AFF_RUST_LIB}"
      DEPENDS ${AFF_RUST_SOURCES}
      COMMENT "Building Rust staticlib libaff_rust.a (${AFF_CPU_ARCH})"
    )
    add_custom_target(aff_rust_accel DEPENDS "${AFF_RUST_LIB}")
    add_dependencies(aff_format aff_rust_accel)
    target_link_libraries(aff_format PUBLIC "${AFF_RUST_LIB}" ${CMAKE_DL_LIBS})
    target_compile_definitions(aff_format PUBLIC AFF_WITH_RUST=1)
    message(STATUS "Rust workspace enabled: ${AFF_CARGO} (RUSTFLAGS=${AFF_RUST_CPU_FLAG_STR})")
  else()
    message(STATUS "Rust accel disabled (cargo not found) — C++ fallback")
  endif()
endif()

enable_testing()

# ---- ONE CMakeLists FOR TWO TREES ---------------------------------------------------------------
#
# The release tree ships src/ and the tools a user needs to quantise and run a model. tests/, bench/
# and the development tools are not in it. Rather than maintain a second CMakeLists that drifts from
# this one, every optional target is guarded on its own source existing: a missing directory is a
# smaller build, never a configure error, and a tree that has everything configures identically.
#
# Anything added below must go through `aff_tool` or inside one of the `AFF_HAVE_*` guards, or it
# will break the configure of whichever tree does not carry it.
function(aff_tool name src)
  if(NOT EXISTS "${CMAKE_SOURCE_DIR}/${src}")
    return()
  endif()
  add_executable(${name} ${src})
  if(ARGN)
    target_link_libraries(${name} PRIVATE ${ARGN})
  endif()
endfunction()

set(AFF_HAVE_TESTS TRUE)

function(aff_cpu_test tgt name)
  if(NOT EXISTS "${CMAKE_SOURCE_DIR}/tests/${tgt}.cpp")
    return()
  endif()
  add_executable(${tgt} tests/${tgt}.cpp)
  target_link_libraries(${tgt} PRIVATE aff_format)
  add_test(NAME ${name} COMMAND ${tgt})
endfunction()

# ---- tools (native Rust workspace binaries) ---------------------------------------------------
if(AFF_RUST AND AFF_CARGO)
  set(AFF_TOOLS_NAMES
    aff-quantize
    aff-info
    aff-cfgcheck
    aff-engramcheck
    aff-exphash
    aff-fp8check
    aff-vitcheck
  )
  set(AFF_TOOLS_OUTS "")
  set(AFF_TOOLS_CMDS "")
  foreach(t IN LISTS AFF_TOOLS_NAMES)
    list(APPEND AFF_TOOLS_OUTS "${CMAKE_BINARY_DIR}/${t}")
    list(APPEND AFF_TOOLS_CMDS
      COMMAND ${CMAKE_COMMAND} -E copy_if_different
              "${CMAKE_BINARY_DIR}/rust-target/release/${t}" "${CMAKE_BINARY_DIR}/${t}"
    )
  endforeach()
  add_custom_command(
    OUTPUT ${AFF_TOOLS_OUTS}
    COMMAND ${CMAKE_COMMAND} -E env
            "RUSTFLAGS=${AFF_RUST_CPU_FLAG_STR}"
            "${AFF_CARGO}" build --offline --release
            --manifest-path "${CMAKE_SOURCE_DIR}/Cargo.toml"
            --target-dir "${CMAKE_BINARY_DIR}/rust-target"
            -p aff-tools --bins
    ${AFF_TOOLS_CMDS}
    DEPENDS ${AFF_RUST_SOURCES}
    COMMENT "Building native Rust CLI tools (${AFF_CPU_ARCH})"
  )
  add_custom_target(aff_tools_stage ALL DEPENDS ${AFF_TOOLS_OUTS})
endif()

add_custom_command(
  OUTPUT "${CMAKE_BINARY_DIR}/aff-bench"
  COMMAND ${CMAKE_COMMAND} -E copy_if_different
          "${CMAKE_SOURCE_DIR}/tools/v41/bench_pp_tg.py" "${CMAKE_BINARY_DIR}/aff-bench"
  COMMAND chmod +x "${CMAKE_BINARY_DIR}/aff-bench"
  DEPENDS "${CMAKE_SOURCE_DIR}/tools/v41/bench_pp_tg.py"
  COMMENT "Staging aff-bench"
)
add_custom_target(aff_bench_stage ALL DEPENDS "${CMAKE_BINARY_DIR}/aff-bench")

# ---- tests --------------------------------------------------------------------------------------
if(AFF_HAVE_TESTS)
  if(AFF_RUST AND AFF_CARGO)
    add_test(NAME cargo_workspace
             COMMAND "${AFF_CARGO}" test --workspace --offline --release
                     --manifest-path "${CMAKE_SOURCE_DIR}/Cargo.toml"
                     --target-dir "${CMAKE_BINARY_DIR}/rust-target")
  endif()
  aff_cpu_test(test_expert_heat expert_heat)
  aff_cpu_test(test_server server)
  aff_cpu_test(test_o_fp8_qdq o_fp8_qdq)
  aff_cpu_test(test_w4_head w4_head)
  aff_cpu_test(test_suffix_draft suffix_draft)
  aff_cpu_test(test_cpu_dispatch cpu_dispatch)
endif()

if(AFF_HIP)
  add_library(aff_gpu STATIC src/gpu/expert_kernel.hip src/gpu/tp_allreduce.hip
                             src/gpu/sampler_gpu.hip src/gpu/moe_plan.hip
                             src/gpu/digest.hip src/gpu/vmem.hip
                             src/gpu/static_placement.hip src/gpu/dense_gpu.hip
                             src/gpu/attention_gpu.hip src/gpu/keepalive.hip
                             src/gpu/batch_kernels.hip src/gpu/attn_flash.hip
                             src/gpu/indexer_gpu.hip src/gpu/compressor_gpu.hip
                             src/gpu/engram_gpu.hip src/gpu/vit_gpu.hip
                             src/gpu/aff_gpu_capi.hip)
  set_source_files_properties(src/gpu/expert_kernel.hip src/gpu/tp_allreduce.hip
                              src/gpu/sampler_gpu.hip src/gpu/moe_plan.hip
                              src/gpu/digest.hip src/gpu/vmem.hip
                              src/gpu/static_placement.hip src/gpu/dense_gpu.hip
                              src/gpu/attention_gpu.hip src/gpu/keepalive.hip
                              src/gpu/batch_kernels.hip src/gpu/attn_flash.hip
                              src/gpu/indexer_gpu.hip src/gpu/compressor_gpu.hip
                              src/gpu/engram_gpu.hip src/gpu/vit_gpu.hip
                              src/gpu/aff_gpu_capi.hip
                              PROPERTIES LANGUAGE HIP)
  target_include_directories(aff_gpu PUBLIC src)
  target_link_libraries(aff_gpu PUBLIC "${AFF_HIP_RT}" aff_format)
  target_compile_options(aff_gpu PUBLIC "${AFF_HIP_INC}")
  target_link_options(aff_gpu PUBLIC "${AFF_HIP_LIBDIR}")
  target_compile_options(aff_gpu PRIVATE -ffp-contract=off)
  if(AFF_HIP_DISABLE_VOPD)
    target_compile_options(aff_gpu PRIVATE "SHELL:-mllvm -amdgpu-enable-vopd=false")
    message(STATUS "HIP VOPD dual-issue disabled on aff_gpu (-mllvm -amdgpu-enable-vopd=false)")
  endif()

  target_compile_definitions(aff_gpu PUBLIC AFF_WITH_HIP __HIP_PLATFORM_AMD__)

  # Compiled as HIP because it uses DeviceBuffer; it is a tool, not a unit test, because it needs a
  # real container to point at.
  if(EXISTS "${CMAKE_SOURCE_DIR}/tools/aff_gpucheck.cpp")
    add_executable(aff-gpucheck tools/aff_gpucheck.cpp)
    set_source_files_properties(tools/aff_gpucheck.cpp PROPERTIES LANGUAGE HIP)
    target_link_libraries(aff-gpucheck PRIVATE aff_gpu aff_format)
  endif()

  if(AFF_HAVE_TESTS)
    # One HIP test: source, LANGUAGE, aff_gpu, register. The block below predates it and is left as
    # it is; new tests use this.
    function(aff_hip_test tgt name)
      if(NOT EXISTS "${CMAKE_SOURCE_DIR}/tests/${tgt}.hip")
        return()
      endif()
      add_executable(${tgt} tests/${tgt}.hip)
      set_source_files_properties(tests/${tgt}.hip PROPERTIES LANGUAGE HIP)
      target_link_libraries(${tgt} PRIVATE aff_gpu aff_format)
      add_test(NAME ${name} COMMAND ${tgt})
    endfunction()

    aff_hip_test(test_moe_recon_tiles moe_recon_tiles)
    aff_hip_test(test_prefetch_ring prefetch_ring)
    aff_hip_test(test_gpu_ports gpu_ports)
    aff_hip_test(test_wave2_kernels wave2_kernels)
    aff_hip_test(test_v41_indexer test_v41_indexer)
    aff_hip_test(test_engram_split_gate engram_split_gate)
    aff_hip_test(test_v510_kernels v510_kernels)
    aff_hip_test(test_v511_kernels v511_kernels)
    aff_hip_test(test_v512_kernels v512_kernels)
    aff_hip_test(test_v513_kernels v513_kernels)
    aff_hip_test(test_v640_kernels v640_kernels)
    aff_hip_test(test_v650_kernels v650_kernels)
    aff_hip_test(test_mxfp4_kernels mxfp4_kernels)
    aff_hip_test(test_mxfp4_bf8_fold mxfp4_bf8_fold)
    aff_hip_test(test_v618_kernels v618_kernels)
    aff_hip_test(test_vit_gpu vit_gpu)
  endif()

  # ---- benches ----------------------------------------------------------------------------------
  #
  # EVERY bench/*.hip is a target, by glob, and the glob is CONFIGURE_DEPENDS so a new file appears
  # without anyone remembering to add it. A bench built by hand once is a bench that keeps reporting
  # success from an aging binary, which is worse than one that does not build at all.
  #
  # EXCLUDE_FROM_ALL so a plain build stays fast; bench/measure.sh names the one it wants and fails
  # if it does not build.
  file(GLOB AFF_BENCH_SRC CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/bench/*.hip)
  if(AFF_BENCH_SRC)
    foreach(src ${AFF_BENCH_SRC})
      get_filename_component(name ${src} NAME_WE)
      add_executable(bench_${name} EXCLUDE_FROM_ALL ${src})
      set_source_files_properties(${src} PROPERTIES LANGUAGE HIP)
      target_link_libraries(bench_${name} PRIVATE aff_gpu aff_format)
      list(APPEND AFF_BENCH_TARGETS bench_${name})
    endforeach()
    add_custom_target(benches DEPENDS ${AFF_BENCH_TARGETS})
  endif()
endif()

# HIP-only, and that is a statement about what it IS rather than a build convenience. Every tier
# `affinity` drives — the dense weights, the KV cache, the expert slabs, the placement engine —
# lives on the cards; without them there is no model resident anywhere and the first forward aborts.
# A CPU-only configure still builds the library, every test, and aff-verify's host reference path.
if(AFF_HIP)
  if(AFF_RUST AND AFF_CARGO)
    set(AFF_CLI_CARGO_BIN "${CMAKE_BINARY_DIR}/rust-target/release/affinity")
    set(AFF_CLI_BIN "${CMAKE_BINARY_DIR}/affinity")
    add_custom_command(
      OUTPUT "${AFF_CLI_BIN}"
      COMMAND ${CMAKE_COMMAND} -E env
              "RUSTFLAGS=${AFF_RUST_CPU_FLAG_STR}"
              "AFF_GPU_LIB_DIR=${CMAKE_BINARY_DIR}"
              "AFF_ROCM_LIB_DIR=${AFF_ROCM_ROOT}/lib"
              "AFF_VERSION=${AFF_VERSION_STR}"
              "AFF_GIT_SHA=${AFF_GIT_SHA_STR}"
              "AFF_BUILD_STAMP=${AFF_BUILD_STAMP_STR}"
              "AFF_BUILD_ID=${AFF_GIT_ID}"
              "${AFF_CARGO}" build --offline --release
              --manifest-path "${CMAKE_SOURCE_DIR}/Cargo.toml"
              --target-dir "${CMAKE_BINARY_DIR}/rust-target"
              -p aff-cli --bin affinity --features hip-link
      COMMAND ${CMAKE_COMMAND} -E copy_if_different
              "${AFF_CLI_CARGO_BIN}" "${AFF_CLI_BIN}"
      DEPENDS aff_gpu aff_format aff_ui aff_rust_accel ${AFF_RUST_SOURCES}
      COMMENT "Building native Rust affinity binary (${AFF_CPU_ARCH} + ${AFF_GPU_ARCH})"
    )
    add_custom_target(affinity_stage ALL DEPENDS "${AFF_CLI_BIN}")
  else()
    message(FATAL_ERROR "Native Rust affinity binary requires AFF_RUST=ON and cargo")
  endif()
endif()

# ---------------------------------------------------------------------------------------------
# GPU consumers, wired LAST.
#
# target_link_libraries needs its target to exist already, so anything naming an executable has to
# come after every add_executable. Getting this wrong fails the configure, and a failed configure
# leaves the previous build directory in place to be rebuilt from — so the symptom is a binary with
# the GPU path compiled out that still looks like it was linked against it.
# ---------------------------------------------------------------------------------------------
if(AFF_HIP)
  foreach(t aff-verify)
    if(TARGET ${t})
      target_link_libraries(${t} PRIVATE aff_gpu)
      target_compile_definitions(${t} PRIVATE AFF_WITH_HIP __HIP_PLATFORM_AMD__)
    endif()
  endforeach()
endif()
