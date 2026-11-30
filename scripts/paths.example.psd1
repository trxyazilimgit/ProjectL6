# Template for local\paths.psd1 (machine-local, not tracked by git).
#
# The file is OPTIONAL. Without it the scripts use these defaults (see scripts\common.ps1):
#   DataRoot     <repo>\data                (shader trees, logs, frame dumps; ignored by git)
#   InstallDir   <repo>\install             (projectl6rt.exe after scripts\build.ps1)
#   PsoDir       %LOCALAPPDATA%\ProjectL6\pso
#   SaveDir      %LOCALAPPDATA%\ProjectL6\saves
#   tools        Visual Studio via vswhere, the Vulkan SDK via VULKAN_SDK, CMake and Ninja from PATH or Visual Studio
#
# The only entries you must give (here or as -GameDir / -GameExe on scripts\play.ps1) are the folder of your own
# copy of the title and its executable's file name.
#
# Copy this file to local\paths.psd1 and keep only the lines you need. A relative path is relative to the
# repository folder ('..\pl6-data' puts the data next to the repository); %VARIABLE% names are expanded.
@{
    GameDir         = 'D:\Games\title'                   # your own copy of the title (required)
    GameExe         = 'title.exe'                        # its executable's file name (required)

    # optional: everything below has a default
    # DataRoot        = '..\pl6-data'
    # ShaderTree      = '..\pl6-data\shaders'            # the installed shader tree (has spirv\)
    # ReferenceTree   = '..\pl6-data\shaders_ref\spirv'  # retranslate --reference
    # WorkDir         = '..\pl6-data\work'               # retranslate --work
    # Overlay         = '..\pl6-data\overlay'            # the title's writable overlay (settings, temp)
    # WitnessSites    = '..\pl6-data\witness_sites'
    # BcpackHistory   = '..\pl6-data\work\bcpack_history'
    # PrecompileExtra = '..\pl6-data\precompile_extra_layer.txt'
    # PsoDir          = '%LOCALAPPDATA%\ProjectL6\pso'
    # SaveDir         = '%LOCALAPPDATA%\ProjectL6\saves'
    # InstallDir      = 'install'
    # VcVars          = 'C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat'
    # VulkanSdk       = 'C:\VulkanSDK\1.4.335.0'
    # CMakeBin        = 'C:\Program Files\CMake\bin'
    # Ninja           = 'C:\tools\ninja.exe'
    # OpusSrc         = 'local\deps\opus-src'            # offline builds: local source copies, else CMake downloads them
    # Sdl3Src         = 'local\deps\sdl3-src'
}
