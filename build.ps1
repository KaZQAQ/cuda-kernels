$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$vcvars = "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"

if (-not (Test-Path $vcvars)) { throw "找不到 vcvars64.bat: $vcvars" }
New-Item -ItemType Directory -Force -Path "$root\build" | Out-Null

# -arch=sm_89 : 4060 是 Ada 架构
# -lineinfo   : 后面用 ncu 看源码行级指标时需要
# /utf-8 : 不加这个，MSVC 会按 GBK 读源文件，中文注释会吃掉后面的代码
$line = 'call "' + $vcvars + '" >nul && nvcc -O3 -std=c++17 -arch=sm_89 -lineinfo ' +
        '-I"' + $root + '\include" ' +
        '-Xcompiler "/O2 /utf-8" ' +
        '"' + $root + '\src\add.cu" ' +
        '"' + $root + '\tests\test_add.cpp" ' +
        '-o "' + $root + '\build\test_add.exe"'

cmd /c $line
if ($LASTEXITCODE -ne 0) { throw "编译失败 (exit $LASTEXITCODE)" }

Write-Host "`n编译成功 -> build\test_add.exe`n" -ForegroundColor Green
