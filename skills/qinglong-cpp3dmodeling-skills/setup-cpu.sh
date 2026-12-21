#!/bin/sh
# Explicit production bootstrap for a new Linux/macOS project. Never run by the viewer.
set -eu
die() { printf '%s\n' "$*" >&2; exit 1; }
system_deps=no
if [ "${1:-}" = "--with-deps" ]; then
    [ "$(uname -s)" = Linux ] || die '--with-deps is for Linux only.'
    system_deps=yes
    shift
fi
[ "$#" -eq 1 ] || die 'Usage: sh setup-cpu.sh [--with-deps] NEW_WORKSPACE'
skill=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
case "$(uname -s)" in Linux|Darwin) ;; *) die "Use setup-uv.ps1 on Windows." ;; esac
for cmd in "${CC:-cc}" "${CXX:-c++}" pkg-config node npm; do
    cmd_bin=${cmd%% *}
    command -v "$cmd_bin" >/dev/null || die "Missing prerequisite: $cmd_bin"
done
node -e 'process.exit(Number(process.versions.node.split(".")[0]) < 22 ? 1 : 0)' || die "Node.js 22+ required."
pkg-config --atleast-version=1.6 libpng || die "Install libpng 1.6 development files."
[ -n "$1" ] && [ ! -e "$1" ] && [ ! -L "$1" ] || die "Use a new workspace; existing paths are not overwritten."
mkdir -- "$1"
CDPATH= cd -- "$1"
work=$(pwd -P)
mkdir input views config build state output
cp -R "$skill/assets/engine" src
mkdir -p tools
for item in "$skill/scripts"/* "$skill/scripts"/.[!.]* "$skill/scripts"/..?*; do
    [ -e "$item" ] || [ -L "$item" ] || continue
    [ "$(basename -- "$item")" = node_modules ] && continue
    cp -R "$item" tools/
done
sh "$skill/setup-uv.sh" "$work"
npm install --prefix tools --ignore-scripts --no-fund --no-audit
if [ "$system_deps" = yes ]; then
    tools/node_modules/.bin/playwright-core install-deps chromium
fi
tools/node_modules/.bin/playwright-core install chromium --only-shell
AVATAR_HEADLESS_TOOLS="$work/tools" .venv/bin/python -B -m unittest discover \
    -s "$skill/tests" -p test_cpu.py -v
echo 'CPU workspace verified.'
echo 'In this directory run: . .venv/bin/activate'
echo 'For headless QA run: export AVATAR_SOFTWARE_RENDERING=1'
