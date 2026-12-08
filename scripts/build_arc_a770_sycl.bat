@echo off
setlocal

if "%~1"=="" (
    echo Usage: %~nx0 ^<path-to-llama.cpp^>
    exit /b 1
)

set "LLAMA_DIR=%~1"
set "BUILD_DIR=%LLAMA_DIR%\build-sycl"

if exist "C:\Program Files (x86)\Intel\oneAPI\setvars.bat" (
    call "C:\Program Files (x86)\Intel\oneAPI\setvars.bat" intel64 vs2022 >nul 2>&1
) else (
    echo ERROR: Intel oneAPI setvars.bat not found. Please install Intel oneAPI Base Toolkit.
    exit /b 1
)

echo [1/2] Configuring CMake for Intel Arc A770 SYCL (F16 + JIT)...
cmake -S "%LLAMA_DIR%" -B "%BUILD_DIR%" -G Ninja ^
    -DGGML_SYCL=ON ^
    -DGGML_SYCL_TARGET=INTEL ^
    -DGGML_SYCL_F16=ON ^
    -DCMAKE_C_COMPILER=cl ^
    -DCMAKE_CXX_COMPILER=icx ^
    -DCMAKE_BUILD_TYPE=Release ^
    -DLLAMA_BUILD_TESTS=ON
if errorlevel 1 (
    echo ERROR: CMake configure failed.
    exit /b 1
)

echo [2/2] Building llama-server, llama-bench, llama-cli, test-backend-ops...
cmake --build "%BUILD_DIR%" --config Release -j --target llama-server llama-bench llama-cli test-backend-ops
if errorlevel 1 (
    echo ERROR: Build failed.
    exit /b 1
)

echo BUILD_SUCCESS: Binaries are in %BUILD_DIR%\bin
endlocal
