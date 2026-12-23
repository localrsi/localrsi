#!/bin/sh
# Cargo runs every compiler call through this script (`build.rustc-wrapper` in `.cargo/config.toml`):
#
#     rustc-wrapper.sh <rustc> <arguments of rustc>
#     sh scripts/rustc-wrapper.sh --self-test        # proves the rules below, CI runs it
#
# A binary keeps the source path of every place that can panic, and most of those paths start with
# the home directory of whoever built it. `trim-paths` is not stable in Cargo, and a configuration
# file cannot name a directory that differs on every machine, so the prefixes are taken here.
#
# Only a compilation whose own `--out-dir` lies in a `release` profile directory is changed: its
# `deps` (`target/release/deps`, `target/<triple>/release/deps`) or a build script's directory below
# `release/build/`. The out-dir is read from `--out-dir DIR` or `--out-dir=DIR`, also inside the
# `@argfile` Cargo passes for a very long command line, never from the suffix of another argument
# (11d). A debugger still finds the sources of a development build.
#
# POSIX sh only: CI runs this with dash.

if [ "${1-}" = --self-test ]; then
    self=$0
    root=$(CDPATH='' cd -- "${0%/*}/.." && pwd -P) || exit 1
    tmp=$(mktemp -d "${TMPDIR:-/tmp}/rustc-wrapper.XXXXXX") || exit 1
    trap 'rm -rf "$tmp"' EXIT
    mkdir "$tmp/bin" "$tmp/empty"
    # A fake sccache that announces itself, so a run through it is visible.
    cat >"$tmp/bin/sccache" <<'EOF'
#!/bin/sh
echo SCCACHE
exec "$@"
EOF
    chmod +x "$tmp/bin/sccache"
    printf '%s\n' --crate-name x --out-dir /w/target/release/deps >"$tmp/argfile"
    failed=0
    fail() {
        echo "rustc-wrapper self-test: $1" >&2
        failed=1
    }
    # The wrapper with `printf '%s\n'` as rustc prints one argument per line. The environment is
    # exactly the assignments given, plus a PATH on which the fake sccache comes first.
    wrap() {
        env -i PATH="$tmp/bin:$PATH" "$@"
    }
    remaps() {
        printf '%s\n' "$1" | sed -n '/^--remap-path-prefix$/{n;p;}'
    }
    has() {
        printf '%s\n' "$2" | grep -Fxq -- "$3" || fail "$1: no line '$3'"
    }

    # Release outputs get every remap: deps, both spellings, a target triple, a build script, its
    # `out`, and an argfile. No other output gets any.
    for case in \
        "--out-dir /w/target/release/deps" \
        "--out-dir=/w/target/release/deps" \
        "--out-dir /w/target/release/deps/" \
        "--out-dir /w/target/aarch64-apple-darwin/release/deps" \
        "--out-dir /w/target/release/build/serde-0123456789abcdef" \
        "--out-dir /w/target/x86_64-unknown-linux-gnu/release/build/ring-0123/out" \
        "@$tmp/argfile"; do
        # shellcheck disable=SC2086 # the case is split into its words on purpose
        out=$(wrap HOME=/u sh "$self" printf '%s\n' --crate-name x $case) || fail "$case: exit $?"
        expected=$(printf '%s\n' /u=/home /u/.cargo=/cargo /u/.rustup=/rustup "$root=/localrsi")
        # Unrelated prefixes keep the order of their lengths; only `root` may sort anywhere.
        [ "$(remaps "$out" | sort)" = "$(printf '%s\n' "$expected" | sort)" ] ||
            fail "$case: remaps were '$(remaps "$out")'"
    done
    for case in \
        "--out-dir /w/target/debug/deps" \
        "--out-dir /w/target/debug/build/serde-0123" \
        "--out-dir /w/target/debug/deps -L dependency=/w/target/release/deps" \
        "-L dependency=/w/target/release/deps" \
        "--extern a=/w/target/release/deps/liba.rlib" \
        "--out-dir /w/target/release/depsx" \
        "--out-dir /w/target/release/examples" \
        "--out-dir"; do
        # shellcheck disable=SC2086
        out=$(wrap HOME=/u sh "$self" printf '%s\n' $case) || fail "$case: exit $?"
        # shellcheck disable=SC2086
        [ "$out" = "$(printf '%s\n' $case)" ] || fail "$case: arguments changed to '$out'"
    done
    # Arguments pass through unchanged, before the remaps.
    out=$(wrap HOME=/u sh "$self" printf '%s\n' --cfg 'feature="a b"' --out-dir /w/target/release/deps)
    [ "$(printf '%s\n' "$out" | sed -n 1,3p)" = "$(printf '%s\n' --cfg 'feature="a b"' --out-dir)" ] ||
        fail "arguments were not passed through: $out"

    # Unset and empty roots are skipped; custom CARGO_HOME and RUSTUP_HOME are used.
    out=$(wrap sh "$self" printf '%s\n' --out-dir /w/target/release/deps)
    [ "$(remaps "$out")" = "$root=/localrsi" ] || fail "no HOME: remaps were '$(remaps "$out")'"
    out=$(wrap HOME= CARGO_HOME= RUSTUP_HOME= sh "$self" printf '%s\n' --out-dir /w/target/release/deps)
    [ "$(remaps "$out")" = "$root=/localrsi" ] || fail "empty HOME: remaps were '$(remaps "$out")'"
    out=$(wrap HOME=/u CARGO_HOME=/opt/cargo RUSTUP_HOME=/opt/rustup sh "$self" printf '%s\n' \
        --out-dir /w/target/release/deps)
    has "custom roots" "$out" /opt/cargo=/cargo
    has "custom roots" "$out" /opt/rustup=/rustup
    printf '%s\n' "$out" | grep -Fq /u/.cargo && fail "custom roots: the default CARGO_HOME was used"

    # When several prefixes fit, rustc takes the last, so the most specific comes last. These roots
    # nest in the reverse of their declaration order: root, RUSTUP_HOME, CARGO_HOME, HOME.
    out=$(wrap HOME="$root/r/c/h/" CARGO_HOME="$root/r/c" RUSTUP_HOME="$root/r" sh "$self" \
        printf '%s\n' --out-dir /w/target/release/deps)
    expected=$(printf '%s\n' "$root=/localrsi" "$root/r=/rustup" "$root/r/c=/cargo" "$root/r/c/h=/home")
    [ "$(remaps "$out")" = "$expected" ] || fail "nesting order: remaps were '$(remaps "$out")'"

    # sccache runs only with LOCALRSI_SCCACHE=1, and a missing one is an error, not a silent skip.
    out=$(wrap HOME=/u sh "$self" printf '%s\n' --out-dir /w/target/release/deps)
    printf '%s\n' "$out" | grep -Fxq SCCACHE && fail "sccache ran without LOCALRSI_SCCACHE=1"
    out=$(wrap HOME=/u LOCALRSI_SCCACHE=yes sh "$self" printf '%s\n' --out-dir /w/target/debug/deps)
    printf '%s\n' "$out" | grep -Fxq SCCACHE && fail "sccache ran with LOCALRSI_SCCACHE=yes"
    out=$(wrap HOME=/u LOCALRSI_SCCACHE=1 sh "$self" printf '%s\n' --out-dir /w/target/debug/deps)
    [ "$(printf '%s\n' "$out" | sed -n 1p)" = SCCACHE ] || fail "LOCALRSI_SCCACHE=1 did not run sccache"
    # `/bin/echo` by its path, so the 127 cannot come from a rustc missing from the empty PATH.
    env -i PATH="$tmp/empty" LOCALRSI_SCCACHE=1 /bin/sh "$self" /bin/echo x >/dev/null 2>&1
    [ $? -eq 127 ] || fail "LOCALRSI_SCCACHE=1 without sccache did not exit 127"

    [ "$failed" -eq 0 ] && echo "rustc-wrapper self-test passed"
    exit "$failed"
fi

# The value of `--out-dir`, from `--out-dir DIR` or `--out-dir=DIR`.
out_dir=
want_out_dir=
note() {
    if [ -n "$want_out_dir" ]; then
        out_dir=$1
        want_out_dir=
        return
    fi
    case $1 in
    --out-dir) want_out_dir=1 ;;
    --out-dir=*) out_dir=${1#--out-dir=} ;;
    esac
}
for argument; do
    if [ -z "$want_out_dir" ] && [ "${argument#@}" != "$argument" ] && [ -f "${argument#@}" ]; then
        # Cargo writes one argument per line.
        while IFS= read -r line || [ -n "$line" ]; do
            note "$line"
        done <"${argument#@}"
    else
        note "$argument"
    fi
done

release=
case ${out_dir%/} in
*/release/deps | release/deps | */release/build/* | release/build/*) release=1 ;;
esac

if [ -n "$release" ]; then
    # Drops trailing slashes, so a path below another is always the longer one.
    trim() {
        trimmed=$1
        while [ "${#trimmed}" -gt 1 ] && [ "${trimmed%/}" != "$trimmed" ]; do
            trimmed=${trimmed%/}
        done
    }
    trim "${HOME-}"
    home=$trimmed
    trim "${CARGO_HOME-}"
    cargo_home=$trimmed
    trim "${RUSTUP_HOME-}"
    rustup_home=$trimmed
    if [ -n "$home" ]; then
        [ -n "$cargo_home" ] || cargo_home=$home/.cargo
        [ -n "$rustup_home" ] || rustup_home=$home/.rustup
    fi
    root=$(CDPATH='' cd -- "${0%/*}/.." 2>/dev/null && pwd -P) || root=
    # When several prefixes fit, rustc takes the last, so they go in order of increasing length:
    # the most specific of any nested pair comes last. Empty ones are skipped.
    while :; do
        best=
        for which in home root cargo rustup; do
            case $which in
            home) prefix=$home to=/home ;;
            root) prefix=$root to=/localrsi ;;
            cargo) prefix=$cargo_home to=/cargo ;;
            rustup) prefix=$rustup_home to=/rustup ;;
            esac
            if [ -n "$prefix" ] && { [ -z "$best" ] || [ "${#prefix}" -lt "${#best_prefix}" ]; }; then
                best=$which best_prefix=$prefix best_to=$to
            fi
        done
        [ -n "$best" ] || break
        set -- "$@" --remap-path-prefix "$best_prefix=$best_to"
        case $best in
        home) home= ;;
        root) root= ;;
        cargo) cargo_home= ;;
        rustup) rustup_home= ;;
        esac
    done
fi

# Caching is opt-in. This wrapper takes the place of a user's own `RUSTC_WRAPPER`, which is nearly
# always sccache, but an sccache that merely happens to be installed is never run unasked.
if [ "${LOCALRSI_SCCACHE-}" = 1 ]; then
    if ! command -v sccache >/dev/null 2>&1; then
        echo "rustc-wrapper.sh: LOCALRSI_SCCACHE=1, but sccache is not on PATH" >&2
        exit 127
    fi
    exec sccache "$@"
fi
exec "$@"
