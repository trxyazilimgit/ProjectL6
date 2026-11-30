@echo off
rem Builds csreplay.exe next to this file. Needs Visual Studio 2022 (C++ workload) and the Vulkan SDK (VULKAN_SDK set
rem by its installer). Visual Studio is found with vswhere.
setlocal
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
for /f "usebackq delims=" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VS=%%i"
if not defined VS (echo Visual Studio with the C++ tools not found & exit /b 1)
if not defined VULKAN_SDK (echo VULKAN_SDK is not set: install the Vulkan SDK & exit /b 1)
call "%VS%\VC\Auxiliary\Build\vcvars64.bat" >nul 2>nul
cd /d %~dp0
cl /nologo /O2 /EHsc /std:c++20 /I ..\..\..\runtime\vk /I "%VULKAN_SDK%\Include" csreplay.cpp /link "%VULKAN_SDK%\Lib\vulkan-1.lib"
