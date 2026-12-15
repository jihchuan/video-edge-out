#!/bin/bash
set -eo pipefail
export PATH="/opt/homebrew/opt/ffmpeg/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:$PATH"
here=$(cd "$(dirname "$0")" && pwd)
trap 'if [ "$?" -ne 0 ] && [ -t 0 ]; then read -r -p "Press Return to close. " _; fi' EXIT

ask() {
    local answer
    read -r -p "$1 [y/N] " answer && [[ "$answer" =~ ^[Yy]([Ee][Ss])?$ ]]
}

if [[ "$(uname -m)" != arm64 || "$(sw_vers -productVersion | cut -d. -f1)" -lt 15 ]]; then
    echo "Use an Apple Silicon Mac with macOS 15 or later. Run Terminal without Rosetta."
    exit 1
fi
if ! xcode-select -p >/dev/null 2>&1 || ! xcrun --find swiftc >/dev/null 2>&1; then
    echo "Apple's Command Line Tools are needed to build the Vision helpers."
    if ask "Show Apple's installation dialog?"; then
        xcode-select --install
        echo "After installation, double-click this file again."
    fi
    exit 1
fi

find_python() {
    local candidate
    for candidate in python3.11 python3 python3.14 python3.13 python3.12 python3.15; do
        if command -v "$candidate" >/dev/null && "$candidate" -I -c 'import sys, venv; sys.exit(sys.version_info < (3, 11))' 2>/dev/null; then
            echo "$candidate"
            return 0
        fi
    done
    return 1
}

missing=()
python=$(find_python) || missing+=(python@3.11)
if ! command -v ffmpeg >/dev/null || ! command -v ffprobe >/dev/null; then
    missing+=(ffmpeg)
fi
if (( ${#missing[@]} )); then
    if ! command -v brew >/dev/null; then
        echo "Missing ${missing[*]}. Install Homebrew with its official .pkg, then double-click again."
        echo "https://docs.brew.sh/Installation"
        if ask "Open the Homebrew installer page?"; then
            open 'https://github.com/Homebrew/brew/releases/latest'
        fi
        exit 1
    fi
    ask "Install ${missing[*]} with Homebrew on this Mac?" || exit 1
    brew install "${missing[@]}"
    hash -r
    python=$(find_python) || { echo "Could not locate Python 3.11 or newer."; exit 1; }
fi
"$python" -I -B "$here/launch.py" "$@"
