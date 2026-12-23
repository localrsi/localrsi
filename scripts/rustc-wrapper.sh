#!/bin/sh
# Cargo runs every compiler call through this script (`build.rustc-wrapper` in `.cargo/config.toml`):
#
#     rustc-wrapper.sh <rustc> <arguments of rustc>
#
# A binary keeps the source path of every place that can panic, and most of those paths start with
# the home directory of whoever built it. `trim-paths` is not stable in Cargo, and a configuration
# file cannot name a directory that differs on every machine, so the prefixes are taken here.
#
# Only calls that write to the `release` directory are changed. A debugger still finds the sources of
# a development build.
for argument; do
    case $argument in */release/deps)
        root=$(cd "${0%/*}/.." && pwd)
        # When several prefixes fit, rustc takes the last.
        set -- "$@" \
            --remap-path-prefix "${HOME:-/nonexistent}=/home" \
            --remap-path-prefix "$root=/localrsi" \
            --remap-path-prefix "${CARGO_HOME:-${HOME:-/nonexistent}/.cargo}=/cargo"
        break
        ;;
    esac
done
# This wrapper replaces the one in a user's own configuration, which is nearly always sccache.
if command -v sccache >/dev/null 2>&1; then
    exec sccache "$@"
fi
exec "$@"
