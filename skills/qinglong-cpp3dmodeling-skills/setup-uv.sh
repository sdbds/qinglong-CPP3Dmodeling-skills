#!/bin/sh
# Explicit production setup only. No sudo, shell-profile changes or viewer startup hooks.
set -eu

die() { printf '%s\n' "$*" >&2; exit 1; }
[ "$#" -le 1 ] || die 'Usage: sh setup-uv.sh [avatar-workspace]'
workspace=$(CDPATH= cd -- "${1:-.}" && pwd -P)
venv=$workspace/.venv
python=$venv/bin/python
managed=$venv/.qinglong-uv
if [ -L "$venv" ] || { [ -e "$venv" ] && { [ ! -f "$venv/pyvenv.cfg" ] || [ ! -x "$python" ]; }; }; then
    die "Refusing to replace an unexpected .venv"
fi

install_uv() (
    set -eu
    archive=uv-$target
    case "$target" in
        x86_64-unknown-linux-gnu) sha=3e1027f26ce8c7e4c32e2277a7fed2cb410f2f1f9320d3df97653d40e21f415b ;;
        aarch64-unknown-linux-gnu) sha=2b80457b950deda12e8d5dc3b9b7494ac143eae47f1fb11b1c6e5a8495a6421e ;;
        x86_64-apple-darwin) sha=dd18420591d625f9b4ca2b57a7a6fe3cce43910f02e02d90e47a4101428de14a ;;
        aarch64-apple-darwin) sha=8a09f0ef51ee7f7170731b4cb8bde5bf9ba6da5304f49a7df6cdab42a1f37b5d ;;
        x86_64-unknown-linux-musl) sha=74544e8755fbc27559e22e29fd561bdc48f91b8bd8323e760a1130f32433bea4 ;;
        aarch64-unknown-linux-musl) sha=d08c08b82cdcaf2bd3d928ffe844d3558dda53f90066db6ef9174157cc763252 ;;
        *) die "Install uv for $target and rerun." ;;
    esac
    command -v curl >/dev/null 2>&1 || die 'Missing prerequisite: curl'
    command -v tar >/dev/null 2>&1 || die 'Missing prerequisite: tar'
    if ! command -v sha256sum >/dev/null 2>&1 && ! command -v shasum >/dev/null 2>&1; then
        die 'Missing prerequisite: sha256sum or shasum'
    fi
    umask 077
    mkdir -p "$bin"
    temp=$(mktemp -d "$bin/download.XXXXXXXX")
    trap 'rm -f "$temp/uv" "$temp/uv.tar.gz"; rmdir "$temp"' EXIT
    curl --proto '=https' --proto-redir '=https' -fsSL --retry 2 --max-time 180 \
        "https://github.com/astral-sh/uv/releases/download/$version/$archive.tar.gz" -o "$temp/uv.tar.gz"
    if command -v sha256sum >/dev/null; then
        digest=$(sha256sum < "$temp/uv.tar.gz")
    else
        digest=$(shasum -a 256 < "$temp/uv.tar.gz")
    fi
    [ "${digest%% *}" = "$sha" ] || die 'uv checksum mismatch. Nothing installed.'
    tar -xzf "$temp/uv.tar.gz" -C "$temp" --strip-components=1 "$archive/uv"
    mv "$temp/uv" "$bin/uv"
)

if command -v uv >/dev/null 2>&1; then
    uv=$(command -v uv)
else
    version=0.10.10
    case "$(uname -m)" in
        x86_64|amd64) arch=x86_64 ;;
        arm64|aarch64) arch=aarch64 ;;
        *) die 'Install uv for this architecture before running setup.' ;;
    esac
    case "$(uname -s)" in
        Linux)
            libc=gnu
            if ldd --version 2>&1 | grep -qi musl; then libc=musl; fi
            target=$arch-unknown-linux-$libc ;;
        Darwin) target=$arch-apple-darwin ;;
        *) die 'Expected Linux or macOS.' ;;
    esac
    bin=${XDG_DATA_HOME:-"$HOME/.local/share"}/qinglong-cpp3dmodeling-skills/uv/$version/$target
    uv=$bin/uv
    if [ ! -x "$uv" ]; then install_uv; fi
fi

"$uv" --version
if [ ! -d "$venv" ]; then
    "$uv" --quiet venv --no-project --python 3.11 "$venv"
    touch "$managed"
fi
if [ -f "$managed" ]; then
    "$uv" --quiet pip install --python "$python" 'numpy==2.2.6' 'Pillow==13.0.0' 'scipy==1.15.2'
fi
"$python" -I -B - <<'PY'
import sys, numpy, PIL, scipy
assert sys.version_info >= (3, 11) and sys.prefix != sys.base_prefix
assert numpy.lib.NumpyVersion(numpy.__version__) >= '1.24.0'
assert tuple(map(int, PIL.__version__.split('.')[:2])) >= (13, 0)
print('Python', sys.version.split()[0], 'Pillow', PIL.__version__)
PY
echo 'Ready. In the workspace, run: . .venv/bin/activate'
