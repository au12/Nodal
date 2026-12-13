#!/usr/bin/env bash
# Packages the `nodal` binary as Nodal.app plus a drag-to-Applications disk image.
#
#   cargo build --release --locked -p nodal-app --bin nodal --target aarch64-apple-darwin
#   scripts/package-macos.sh [target-triple]            # default: aarch64-apple-darwin
#
# Signing (optional): with the DEVELOPER_ID_* and APPLE_API_KEY_* secrets in the environment,
# scripts/apple-sign.sh signs the app with a Developer ID (hardened runtime), then signs, notarizes
# and staples the disk image. Without them the app is ad-hoc signed: it runs, but Gatekeeper asks
# once on first launch (System Settings → Privacy & Security → Open Anyway).
set -euo pipefail
cd "$(dirname "$0")/.."

TARGET=${1:-aarch64-apple-darwin}
BIN=${BIN:-target/$TARGET/release/nodal}
VERSION=$(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml | head -1)
BUILD=${BUILD_NUMBER:-$VERSION}
ARCH=${TARGET%%-*}
[ "$ARCH" = aarch64 ] && ARCH=arm64
OUT=dist/macos
APP="$OUT/Nodal.app"
[ -x "$BIN" ] || { echo "error: $BIN not found — build it first" >&2; exit 1; }

echo "==> Nodal.app $VERSION ($BUILD) for $ARCH"
rm -rf "$OUT" && mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
cp "$BIN" "$APP/Contents/MacOS/nodal"
cp packaging/macos/Nodal.icns "$APP/Contents/Resources/Nodal.icns"
cp LICENSE "$APP/Contents/Resources/LICENSE.txt"
sed -e "s/@VERSION@/$VERSION/g" -e "s/@BUILD@/$BUILD/g" packaging/macos/Info.plist.in > "$APP/Contents/Info.plist"
printf 'APPL????' > "$APP/Contents/PkgInfo"

if [ "$(uname -s)" != Darwin ]; then
  echo "bundle written to $APP (code signing and the disk image need macOS)"
  exit 0
fi
plutil -lint "$APP/Contents/Info.plist"

# --- code signing ------------------------------------------------------------------------
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
scripts/apple-sign.sh setup
SIGNED=$( [ -n "${DEVELOPER_ID_APP_P12:-}" ] && echo 1 || echo 0 )
if [ "$SIGNED" = 1 ]; then
  echo "==> signing with Developer ID (hardened runtime)"
  scripts/apple-sign.sh app "$APP"
else
  echo "==> ad-hoc signing (no Developer ID configured)"
  codesign --force --sign - "$APP"
fi
codesign --verify --strict --verbose=2 "$APP"

# --- disk image ----------------------------------------------------------------------------
DMG="$OUT/Nodal-$VERSION-macos-$ARCH.dmg"
STAGE="$TMP/dmg"
mkdir -p "$STAGE"
cp -R "$APP" "$STAGE/"
ln -s /Applications "$STAGE/Applications"
# hdiutil occasionally fails with "Resource busy" on CI runners; retry a few times.
for attempt in 1 2 3 4 5; do
  hdiutil create -volname "Nodal" -srcfolder "$STAGE" -ov -format UDZO "$DMG" >/dev/null && break
  [ "$attempt" = 5 ] && { echo "error: hdiutil create failed" >&2; exit 1; }
  echo "hdiutil create failed (attempt $attempt), retrying…" >&2
  sleep $((attempt * 3))
done
if [ "$SIGNED" = 1 ]; then
  scripts/apple-sign.sh file "$DMG"
  scripts/apple-sign.sh notarize "$DMG"
  scripts/apple-sign.sh check "$DMG"
fi
echo "==> $DMG"
