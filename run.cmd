@echo off
setlocal
pushd "%~dp0" || exit /b 1
if not exist ".venv\Scripts\python.exe" (
    >&2 echo Project Python not found: .venv\Scripts\python.exe
    popd
    exit /b 1
)
set "BEAR_TUI_ENCODING="
if "%~1"=="" set "BEAR_TUI_ENCODING=-X utf8"
".venv\Scripts\python.exe" %BEAR_TUI_ENCODING% -m repo_agent %*
set "BEAR_EXIT_CODE=%ERRORLEVEL%"
popd
exit /b %BEAR_EXIT_CODE%
