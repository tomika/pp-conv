@echo off
rem Builds the pp-conv image (it contains no model) with podman, docker or wslc: the first one
rem that answers, or PPCONV_ENGINE (see engine.cmd). Extra build options may follow, e.g.
rem   build.cmd --build-arg BASE=ghcr.io/ggml-org/llama.cpp:server-cuda13
rem   build.cmd --target runtime        (skips the tests, development only)
setlocal
call "%~dp0engine.cmd" || exit /b 1
echo Building localhost/pp-conv:latest with %ENGINE%
"%EXE%" build -t localhost/pp-conv:latest %* "%~dp0."
exit /b %ERRORLEVEL%
