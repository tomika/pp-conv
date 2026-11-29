@echo off
rem Starts the pp-conv service on http://127.0.0.1:8787/ with podman, docker or wslc: the first
rem one that answers, or PPCONV_ENGINE (see engine.cmd; use the engine the image was built with).
rem The GPU is handed over: podman gets WSL's /dev/dxg and /usr/lib/wsl (no NVIDIA container
rem toolkit needed), docker and wslc get --gpus all. PPCONV_GPU=none starts it without a GPU.
rem Extra run options go before the image, e.g. run.cmd -v pic2chp-models:/import:ro
setlocal
call "%~dp0engine.cmd" || exit /b 1
set "OPTIONS=--init --restart unless-stopped"
set "GPU=--gpus all"
if /i "%ENGINE%"=="podman" set "GPU=--device /dev/dxg -v /usr/lib/wsl:/usr/lib/wsl:ro"
rem wslc has no --init and knows only the restart policies no and always
if /i "%ENGINE%"=="wslc" set "OPTIONS=--restart always"
if /i "%PPCONV_GPU%"=="none" set "GPU="
"%EXE%" rm -f pp-conv >nul 2>&1
"%EXE%" run -d --name pp-conv %OPTIONS% -p 127.0.0.1:8787:8787 -v pp-conv-data:/data %GPU% %* localhost/pp-conv:latest
if errorlevel 1 (
  echo pp-conv: the container did not start with %ENGINE%. Without a usable GPU: set PPCONV_GPU=none 1>&2
  exit /b 1
)
echo pp-conv runs with %ENGINE%: http://127.0.0.1:8787/
