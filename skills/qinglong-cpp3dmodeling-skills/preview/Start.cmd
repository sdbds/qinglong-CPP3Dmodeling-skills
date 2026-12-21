@echo off
setlocal DisableDelayedExpansion
set "NODE_OPTIONS="
set "NODE_PATH="
set "NODE_COMPILE_CACHE="
set "NODE_EXTRA_CA_CERTS="
set "NODE_V8_COVERAGE="
set "NODE_REDIRECT_WARNINGS="
set "NODE_REPL_HISTORY="
cd /d "%~dp0"
set "TARGET_DIR=%~1"
if not defined TARGET_DIR goto :run
:strip_slash
if not "%TARGET_DIR:~-1%"=="\" goto :check_slash
if "%TARGET_DIR%"=="\" goto :check_slash
if "%TARGET_DIR:~1%"==":\" goto :check_slash
set "TARGET_DIR=%TARGET_DIR:~0,-1%"
goto :strip_slash
:check_slash
if "%TARGET_DIR:~-1%"=="\" set "TARGET_DIR=%TARGET_DIR%\"
:run
if exist "%~dp0runtime\node.exe" (
  "%~dp0runtime\node.exe" --no-global-search-paths --no-addons "%~dp0launcher.mjs" "%TARGET_DIR%"
) else (
  node.exe --no-global-search-paths --no-addons "%~dp0launcher.mjs" "%TARGET_DIR%"
)
if errorlevel 1 pause
endlocal
