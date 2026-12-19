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
if exist "%~dp0runtime\node.exe" (
  "%~dp0runtime\node.exe" --no-global-search-paths --no-addons "%~dp0launcher.mjs" "%~1"
) else (
  node.exe --no-global-search-paths --no-addons "%~dp0launcher.mjs" "%~1"
)
if errorlevel 1 pause
endlocal
