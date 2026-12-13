#!/bin/bash
# Developer ID signing and notarization for CI (the same file is in each au12 Mac repo).
#
#   apple-sign.sh setup                    import the certificates; exports SIGNED=1 and the identities to $GITHUB_ENV
#   apple-sign.sh app  App.app [ents]      sign everything inside App.app (inside out), then the app; hardened runtime
#   apple-sign.sh file path [identifier]   sign one loose executable or a .dmg
#   apple-sign.sh notarize path            notarize a .pkg, .dmg or .app (an .app is zipped to send) and staple it
#   apple-sign.sh check path               show what Gatekeeper thinks of it
#
# Reads these secrets from the environment. With none of them set every command does nothing
# (exit 0), so forks and pull requests still build, just unsigned:
#   DEVELOPER_ID_APP_P12, DEVELOPER_ID_INSTALLER_P12   base64 .p12 files
#   DEVELOPER_ID_P12_PASSWORD                          their password
#   APPLE_API_KEY_P8, APPLE_API_KEY_ID, APPLE_API_ISSUER_ID   App Store Connect API key (notarization)
set -euo pipefail

TMP_ROOT="${RUNNER_TEMP:-${TMPDIR:-/tmp}}"
KEYCHAIN="$TMP_ROOT/au12-signing.keychain-db"
KEY_FILE="$TMP_ROOT/au12-AuthKey.p8"

note() { echo "apple-sign: $*"; }
die()  { echo "::error::apple-sign: $*" >&2; exit 1; }
signing() { [ -n "${DEVELOPER_ID_APP_P12:-}" ]; }

setenv() {   # NAME VALUE → this shell, and later steps when running in GitHub Actions
  export "$1=$2"
  [ -n "${GITHUB_ENV:-}" ] && echo "$1=$2" >> "$GITHUB_ENV"
  return 0
}

identity() {  # "Developer ID Application" → the full name of the identity in our keychain
  security find-identity -v "$KEYCHAIN" 2>/dev/null | sed -n "s/.*\"\($1: .*\)\"$/\1/p" | head -1
}

cmd_setup() {
  if ! signing; then
    note "no DEVELOPER_ID_APP_P12 secret: building unsigned (ad-hoc)"
    setenv SIGNED 0
    return 0
  fi
  local pw kpw; pw="${DEVELOPER_ID_P12_PASSWORD:-}"
  kpw=$(openssl rand -hex 24)
  security delete-keychain "$KEYCHAIN" >/dev/null 2>&1 || true
  security create-keychain -p "$kpw" "$KEYCHAIN"
  security set-keychain-settings -lut 21600 "$KEYCHAIN"
  security unlock-keychain -p "$kpw" "$KEYCHAIN"
  local n=0 var
  for var in DEVELOPER_ID_APP_P12 DEVELOPER_ID_INSTALLER_P12; do
    [ -n "${!var:-}" ] || continue
    n=$((n + 1))
    printf '%s' "${!var}" | base64 --decode > "$TMP_ROOT/cert$n.p12"
    # The same .p12 holding both certificates is fine: a duplicate import is not an error.
    local out
    out=$(security import "$TMP_ROOT/cert$n.p12" -k "$KEYCHAIN" -P "$pw" -f pkcs12 -A \
          -T /usr/bin/codesign -T /usr/bin/productsign -T /usr/bin/productbuild 2>&1) \
      || printf '%s' "$out" | grep -q "already exists" \
      || { rm -f "$TMP_ROOT/cert$n.p12"; die "couldn't import $var: $out (check DEVELOPER_ID_P12_PASSWORD)"; }
    rm -f "$TMP_ROOT/cert$n.p12"
  done
  security set-key-partition-list -S apple-tool:,apple:,codesign: -s -k "$kpw" "$KEYCHAIN" >/dev/null
  # shellcheck disable=SC2046
  security list-keychains -d user -s "$KEYCHAIN" $(security list-keychains -d user | tr -d '"')

  local app inst
  app=$(identity "Developer ID Application")
  inst=$(identity "Developer ID Installer")
  [ -n "$app" ] || { security find-identity -v "$KEYCHAIN"; die "no Developer ID Application identity after importing DEVELOPER_ID_APP_P12 (wrong password, or the .p12 has no private key?)"; }
  setenv SIGNED 1
  setenv APP_IDENTITY "$app"
  note "application identity: $app"
  if [ -n "$inst" ]; then
    setenv INSTALLER_IDENTITY "$inst"
    setenv SIGN_IDENTITY "$inst"          # what make_pkg.sh reads
    note "installer identity:   $inst"
  else
    note "no Developer ID Installer identity: installer packages stay unsigned"
  fi
  setenv APPLE_SIGN_KEYCHAIN "$KEYCHAIN"

  if [ -n "${APPLE_API_KEY_P8:-}" ] && [ -n "${APPLE_API_KEY_ID:-}" ] && [ -n "${APPLE_API_ISSUER_ID:-}" ]; then
    # Accept the key base64'd (what the setup script stores) or pasted as-is.
    if printf '%s' "$APPLE_API_KEY_P8" | grep -q "BEGIN PRIVATE KEY"; then printf '%s\n' "$APPLE_API_KEY_P8" > "$KEY_FILE"
    else printf '%s' "$APPLE_API_KEY_P8" | base64 --decode > "$KEY_FILE"; fi
    grep -q "BEGIN PRIVATE KEY" "$KEY_FILE" || die "APPLE_API_KEY_P8 isn't an App Store Connect key"
    chmod 600 "$KEY_FILE"
    setenv NOTARIZE 1
    note "notarization: on (key $APPLE_API_KEY_ID)"
  else
    setenv NOTARIZE 0
    note "notarization: off (APPLE_API_KEY_* secrets missing)"
  fi
}

load() {   # works in the same step as setup too (its exports only reach later steps)
  [ -n "${APP_IDENTITY:-}" ] || APP_IDENTITY=$(identity "Developer ID Application")
  [ -n "$APP_IDENTITY" ] || die "run 'apple-sign.sh setup' first"
  if [ -z "${NOTARIZE:-}" ]; then
    if [ -f "$KEY_FILE" ]; then NOTARIZE=1; else NOTARIZE=0; fi
  fi
}

is_macho() { file -b "$1" 2>/dev/null | grep -q "Mach-O"; }

current_identifier() {   # keep the identifier build.sh gave a helper (e.g. com.au12.tearoff.cli)
  codesign -dv "$1" 2>&1 | sed -n 's/^Identifier=//p'
}

sign_one() {  # path [identifier] [entitlements]
  local path="$1" ident="${2:-}" ents="${3:-}" args
  [ -z "$ident" ] && ident=$(current_identifier "$path")
  args=(--force --timestamp --options runtime --sign "$APP_IDENTITY" --keychain "$KEYCHAIN")
  [ -n "$ident" ] && args+=(--identifier "$ident")
  [ -n "$ents" ] && args+=(--entitlements "$ents")
  codesign "${args[@]}" "$path"
}

cmd_app() {
  local app="${1:?App.app}" ents="${2:-}"
  signing || { note "unsigned build: leaving $app ad-hoc signed"; return 0; }
  load
  local main f
  main=$(/usr/libexec/PlistBuddy -c 'Print :CFBundleExecutable' "$app/Contents/Info.plist")
  # Inside out: nested bundles and loose Mach-O files first (deepest paths first), the app last.
  while IFS= read -r f; do
    [ "$f" = "$app/Contents/MacOS/$main" ] && continue
    sign_one "$f"
  done < <(
    { find "$app/Contents" -type d \( -name "*.framework" -o -name "*.app" -o -name "*.appex" -o -name "*.xpc" \) -prune -print
      find "$app/Contents" -type f \( -perm -u+x -o -name "*.dylib" -o -name "*.so" \) -not -path "*/_CodeSignature/*" | while IFS= read -r x; do
        case "${x#"$app"/Contents/}" in *.framework/*|*.app/*|*.appex/*|*.xpc/*) continue ;; esac
        is_macho "$x" && echo "$x"
      done
    } | awk '{ print length, $0 }' | sort -rn | cut -d' ' -f2-
  )
  sign_one "$app" "" "$ents"
  codesign --verify --deep --strict --verbose=2 "$app"
  note "signed $app"
}

cmd_file() {
  local path="${1:?path}" ident="${2:-}"
  signing || return 0
  load
  case "$path" in
    *.dmg) codesign --force --timestamp --sign "$APP_IDENTITY" --keychain "$KEYCHAIN" "$path" ;;
    *) sign_one "$path" "$ident" ;;
  esac
  note "signed $path"
}

cmd_notarize() {
  local path="${1:?path}" send out id status
  signing || return 0
  load
  [ "$NOTARIZE" = 1 ] || { note "notarization off: skipping $path"; return 0; }
  send="$path"
  if [[ "$path" == *.app ]]; then
    send="$TMP_ROOT/$(basename "$path" .app)-notarize.zip"
    rm -f "$send"; ditto -c -k --keepParent "$path" "$send"
  fi
  note "notarizing $(basename "$path")…"
  local auth=(--key "$KEY_FILE" --key-id "$APPLE_API_KEY_ID" --issuer "$APPLE_API_ISSUER_ID")
  for attempt in 1 2 3; do
    if out=$(xcrun notarytool submit "$send" "${auth[@]}" --wait --timeout 45m --output-format json 2>&1); then break; fi
    # A network hiccup gets retried; an answer from Apple doesn't.
    if printf '%s' "$out" | grep -q '"status"'; then break; fi
    [ "$attempt" = 3 ] && { echo "$out"; die "notarytool couldn't submit $(basename "$path")"; }
    note "submit failed (attempt $attempt), retrying in $((attempt * 20))s: $(printf '%s' "$out" | tail -1)"
    sleep $((attempt * 20))
  done
  id=$(printf '%s' "$out" | /usr/bin/python3 -c 'import json,sys; print(json.loads(sys.stdin.read().strip().splitlines()[-1]).get("id",""))' 2>/dev/null || true)
  status=$(printf '%s' "$out" | /usr/bin/python3 -c 'import json,sys; print(json.loads(sys.stdin.read().strip().splitlines()[-1]).get("status",""))' 2>/dev/null || true)
  if [ "$status" != "Accepted" ]; then
    echo "$out"
    [ -n "$id" ] && xcrun notarytool log "$id" "${auth[@]}" || true
    die "Apple didn't accept $(basename "$path") (status: ${status:-unknown}); the log above says why"
  fi
  [ "$send" != "$path" ] && rm -f "$send"
  for attempt in 1 2 3 4 5; do
    xcrun stapler staple "$path" && break
    [ "$attempt" = 5 ] && die "couldn't staple $path"
    sleep $((attempt * 10))   # the ticket can take a moment to reach Apple's CDN
  done
  note "notarized and stapled $(basename "$path")"
}

cmd_check() {
  local path="${1:?path}"
  case "$path" in
    *.pkg) spctl --assess --type install -vv "$path" 2>&1 || true; pkgutil --check-signature "$path" || true ;;
    *.dmg) spctl --assess --type open --context context:primary-signature -vv "$path" 2>&1 || true ;;
    *) spctl --assess --type execute -vv "$path" 2>&1 || true ;;
  esac
}

case "${1:-}" in
  setup) shift; cmd_setup "$@" ;;
  app) shift; cmd_app "$@" ;;
  file) shift; cmd_file "$@" ;;
  notarize) shift; cmd_notarize "$@" ;;
  check) shift; cmd_check "$@" ;;
  *) sed -n '2,15p' "$0"; exit 2 ;;
esac
