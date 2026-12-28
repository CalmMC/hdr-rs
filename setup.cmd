@echo off
rem Builds hdr-rs and fetches its models. Double-click it, or run it from a terminal.
setlocal
cd /d "%~dp0"
set "PATH=%USERPROFILE%\.cargo\bin;%PATH%"

where cargo >nul 2>nul
if errorlevel 1 (
    echo Rust and the Visual Studio C++ Build Tools are needed to build hdr-rs. They are free.
    choice /m "Install them now with winget"
    if errorlevel 2 goto :manual
    winget install -e --id Microsoft.VisualStudio.2022.BuildTools --override "--wait --passive --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"
    winget install -e --id Rustlang.Rustup
    where cargo >nul 2>nul
    if errorlevel 1 (
        echo Close this window and run setup.cmd again, so that Windows finds what was installed.
        pause
        exit /b 1
    )
)

cargo build --release
if errorlevel 1 (
    echo The build failed. The messages above say why.
    pause
    exit /b 1
)
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0get-models.ps1"
echo.
echo Start the program with target\release\hdr-rs.exe
pause
exit /b 0

:manual
echo Install Rust from https://rustup.rs and the Build Tools from
echo https://visualstudio.microsoft.com/visual-cpp-build-tools/ then run setup.cmd again.
pause
exit /b 1
