@echo off
rem Picks the container engine for build.cmd and run.cmd and sets ENGINE (its name) and EXE
rem (the command): PPCONV_ENGINE when set (podman, docker or wslc), otherwise the first of
rem podman, docker and wslc that is installed and answers. Every engine keeps its own images,
rem so build and run with the same one (set PPCONV_ENGINE when several are running).
set "ENGINE="
set "EXE="
set "WSL_UTF8=1"
if defined PPCONV_ENGINE (
  call :probe %PPCONV_ENGINE%
) else (
  for %%E in (podman docker wslc) do if not defined ENGINE call :probe %%E
)
if defined ENGINE exit /b 0
if defined PPCONV_ENGINE (
  echo pp-conv: PPCONV_ENGINE=%PPCONV_ENGINE% is not installed or does not answer. 1>&2
) else (
  echo pp-conv: no working container engine: podman, docker or wslc. Is it started? ^(podman machine start^) 1>&2
)
exit /b 1

:probe
set "EXE=%~1"
where "%~1" >nul 2>&1 || (
  if /i not "%~1"=="wslc" exit /b 0
  if not exist "%ProgramFiles%\WSL\wslc.exe" exit /b 0
  set "EXE=%ProgramFiles%\WSL\wslc.exe"
)
"%EXE%" info >nul 2>&1 && set "ENGINE=%~1"
exit /b 0
