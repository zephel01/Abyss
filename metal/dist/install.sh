#!/bin/bash
# install.sh - install the prebuilt abyss-metal (macOS, Apple silicon) from the GitHub release.
#   curl -fsSL https://raw.githubusercontent.com/zephel01/Abyss/metal/metal/dist/install.sh | bash
#   curl -fsSL .../install.sh | bash -s -- [--tag metal-vX.Y.Z-preview] [--dir ~/abyss-metal]
# Takes the newest release whose tag starts with metal-v and that has abyss-metal-macos-arm64.tar.gz (or --tag),
# checks its SHA-256, and unpacks it to <dir>/<tag> with <dir>/current pointing at it (default dir ~/abyss-metal;
# an older version stays where it was).  Downloading with curl puts no quarantine mark on the files, so macOS does
# not block the binaries (they are signed ad hoc, not notarised); the mark is cleared anyway.  Needs nothing but
# what macOS has: curl, tar, shasum.  Next steps: <dir>/current/README.txt (./abyss-metal-test, the model, ./start.sh).
set -euo pipefail
REPO=zephel01/Abyss
ASSET=abyss-metal-macos-arm64
TAG=${ABYSS_METAL_TAG:-}
DIR=${ABYSS_METAL_DIR:-$HOME/abyss-metal}
# the release list, page by page ({page}: 1, 2, ...; CUDA releases come often, so a metal one can be pages back)
API=${ABYSS_METAL_API:-https://api.github.com/repos/$REPO/releases?per_page=100&page=\{page\}}   # (tests: local files)
PAGES=${ABYSS_METAL_PAGES:-10}
while [ $# -gt 0 ]; do
    case $1 in
        --tag) TAG=$2; shift 2 ;;
        --dir) DIR=$2; shift 2 ;;
        -h|--help) echo "install.sh [--tag metal-vX.Y.Z-preview] [--dir DIR]  (default: the newest release, ~/abyss-metal)"; exit 0 ;;
        *) echo "install.sh: unknown option $1" >&2; exit 2 ;;
    esac
done
die() { echo "install.sh: $*" >&2; exit 1; }

# this Mac: macOS 15 or later on Apple silicon (also when the shell runs under Rosetta)
[ "$(uname -s)" = Darwin ] || die "abyss-metal is for macOS (Apple silicon); this is $(uname -s)"
[ "$(uname -m)" = arm64 ] || [ "$(sysctl -n hw.optional.arm64 2>/dev/null || echo 0)" = 1 ] \
    || die "abyss-metal needs Apple silicon (M1 or later); this Mac is $(uname -m)"
OSV=$(sw_vers -productVersion)
[ "${OSV%%.*}" -ge 15 ] || die "abyss-metal needs macOS 15 or later; this Mac has $OSV"

# the release: the newest one with the archive (the list is newest first), or the tag asked for
if [ -z "$TAG" ]; then
    URL=
    for ((n = 1; n <= PAGES; n++)); do
        if ! LIST=$(curl -fsSL "${API//\{page\}/$n}"); then
            [ "$n" -gt 1 ] && break
            die "cannot read the release list from GitHub's API (offline or rate-limited?); \
try again later, or pass --tag <tag> from https://github.com/$REPO/releases"
        fi
        URL=$(echo "$LIST" | grep -o "\"browser_download_url\": *\"[^\"]*/download/metal-v[^/\"]*/$ASSET.tar.gz\"" \
            | head -1 | sed 's/^[^:]*: *"//; s/"$//') || true
        [ -z "$URL" ] || break
        echo "$LIST" | grep -q '"tag_name"' || break   # past the last page
    done
    [ -n "$URL" ] || die "no published metal-v* release has $ASSET.tar.gz yet (https://github.com/$REPO/releases)"
    TAG=${URL%/*}; TAG=${TAG##*/}
else
    URL=https://github.com/$REPO/releases/download/$TAG/$ASSET.tar.gz
fi
case $TAG in metal-v*) ;; *) die "not an abyss-metal release tag: $TAG (they start with metal-v)" ;; esac
DEST=$DIR/$TAG
if [ -e "$DEST" ]; then
    echo "install.sh: $TAG is installed already: $DEST"
    ln -sfn "$TAG" "$DIR/current"
    echo "  $DIR/current -> $TAG"
    exit 0
fi

echo "install.sh: $TAG -> $DEST"
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
curl -fL --progress-bar -o "$T/$ASSET.tar.gz" "$URL" || die "download failed: $URL"
curl -fsSL -o "$T/$ASSET.tar.gz.sha256" "$URL.sha256" || die "download failed: $URL.sha256"
(cd "$T" && shasum -a 256 -c "$ASSET.tar.gz.sha256") || die "SHA-256 mismatch: the download is broken, try again"
mkdir -p "$T/x"
tar -xzf "$T/$ASSET.tar.gz" -C "$T/x"
[ -x "$T/x/$ASSET/abyss-metal" ] && [ -f "$T/x/$ASSET/abyss.metallib" ] || die "the archive has no abyss-metal / abyss.metallib"
xattr -dr com.apple.quarantine "$T/x/$ASSET" 2>/dev/null || true
mkdir -p "$DIR"
mv "$T/x/$ASSET" "$DEST"
ln -sfn "$TAG" "$DIR/current"

# which model this Mac's memory takes (start.sh picks the same; ABYSS_TEST_MEM_MB pretends, as there)
GB=$(( $(sysctl -n hw.memsize 2>/dev/null || echo 0) / 1073741824 ))
[ -z "${ABYSS_TEST_MEM_MB:-}" ] || GB=$(( ABYSS_TEST_MEM_MB / 1024 ))
if [ "$GB" -le 0 ]; then MODEL="the model (about 23-36 GB with the engram, by this Mac's memory)"
elif [ "$GB" -ge 36 ]; then MODEL="the model for this Mac's $GB GB (UD-Q4_K_XL, about 36 GB with the engram)"
elif [ "$GB" -ge 24 ]; then MODEL="the model for this Mac's $GB GB (UD-IQ2_M, about 27 GB with the engram)"
else MODEL="the model for this Mac's $GB GB (UD-IQ2_XXS, about 23 GB with the engram)"; fi
cat <<EOF

Installed: $DEST  ($DIR/current points here)
Next:
  cd "$DIR/current"
  ./abyss-metal-test          # this Mac's GPU, no model needed (last line "OK: N passed, 0 failed")
  # $MODEL and ./start.sh: see README.txt in that folder
EOF
