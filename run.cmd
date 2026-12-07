@echo off
setlocal
pushd "%~dp0" || exit /b 1
if not exist ".venv\Scripts\python.exe" (
    >&2 echo Project Python not found: .venv\Scripts\python.exe
    popd
    exit /b 1
)
".venv\Scripts\python.exe" -m agents.main %*
set "BEAR_EXIT_CODE=%ERRORLEVEL%"
popd
exit /b %BEAR_EXIT_CODE%
