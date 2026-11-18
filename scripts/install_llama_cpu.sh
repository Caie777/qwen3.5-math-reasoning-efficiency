#!/usr/bin/env bash
# Install only the audited upstream Linux x86-64 CPU release. No sudo or model downloads.
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
tag=b12257
commit=17701e48d7fa3b7dac949cb9e5e6d241a382333c
archive_name="llama-$tag-bin-ubuntu-x64.tar.gz"
archive_sha=75c55c9d5c4b620cf305c034149ea2ed33832542af78b719f3888af1d1359996
server_sha=4a4a4f0da0714a9b654a21868c8dbdc706a193fab62f848854dae470d6bc6ed4
url="https://github.com/ggml-org/llama.cpp/releases/download/$tag/$archive_name"
parent="$root/third_party/llama.cpp"
dest="$parent/bin"

if [[ $# -gt 1 || ${1:-} == --help || ${1:-} == -h ]]; then
    printf 'Usage: bash %s [local-release-archive]\n pinned archive: %s\n' "$0" "$url"
    if [[ $# -gt 1 ]]; then exit 2; fi
    exit 0
fi
[[ $(uname -sm) == 'Linux x86_64' ]] || { echo 'Requires Linux x86-64.' >&2; exit 2; }
check_version() {
    local directory=$1 seen
    seen=$(sha256sum -- "$directory/llama-server")
    [[ ${seen%% *} == "$server_sha" ]] || return 1
    seen=$("$directory/llama-server" --version 2>&1) || { printf '%s\n' "$seen" >&2; return 1; }
    [[ $seen == *"build ${tag#b}, commit ${commit:0:9}"* ]] || return 1
    printf '%s\n' "$seen"
}

if [[ -e $dest || -L $dest ]]; then
    check_version "$dest" || { echo "Refusing to replace an unverified installation at $dest." >&2; exit 2; }
    printf 'Already installed: %s\n' "$dest/llama-server"
    exit 0
fi
mkdir -p -- "$parent"
work=$(mktemp -d -- "$parent/.install.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
if [[ $# == 1 ]]; then
    archive=$1
else
    archive="$work/$archive_name"
    curl --fail --silent --show-error --location --proto '=https' --proto-redir '=https' \
        --retry 2 --connect-timeout 15 --max-time 180 --output "$archive" "$url"
fi
seen=$(sha256sum -- "$archive")
[[ ${seen%% *} == "$archive_sha" ]] || { echo "Release archive SHA-256 mismatch: $archive" >&2; exit 2; }
mkdir -- "$work/bin"
tar -xzf "$archive" -C "$work/bin" --strip-components=1 --no-same-owner
check_version "$work/bin"
mv -T -- "$work/bin" "$dest"
printf 'Installed: %s\n' "$dest/llama-server"
