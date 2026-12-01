#!/usr/bin/env bash
set -euo pipefail

vcpkg_dir=external/vcpkg
metadata="$vcpkg_dir/scripts/vcpkg-tool-metadata.txt"

metadata_value() {
  sed -n "s/^$1=//p" "$metadata" | tr -d '\r'
}

release=$(metadata_value VCPKG_TOOL_RELEASE_TAG)
case "$RUNNER_OS/$RUNNER_ARCH" in
  Linux/X64)
    asset=vcpkg-glibc
    executable="$vcpkg_dir/vcpkg"
    hash_command=sha512sum
    expected_hash=$(metadata_value VCPKG_GLIBC_SHA)
    ;;
  Windows/X64)
    asset=vcpkg.exe
    executable="$vcpkg_dir/vcpkg.exe"
    hash_command=sha256sum
    # Windows digests come from the microsoft/vcpkg-tool release assets.
    case "$release" in
      2026-09-26) expected_hash=2a4ae1467b9e797964c60c919d057b9e5dc1ec03f4b9632c1150026db25201f2 ;;
      *)
        echo "No pinned SHA-256 for vcpkg.exe release $release. Update bootstrap.sh with the published asset digest." >&2
        exit 1
        ;;
    esac
    ;;
  *)
    echo "Unsupported vcpkg bootstrap platform $RUNNER_OS/$RUNNER_ARCH." >&2
    exit 1
    ;;
esac

if [[ -z "$release" || -z "$expected_hash" ]]; then
  echo "Missing vcpkg release or checksum in $metadata." >&2
  exit 1
fi

verify_hash() {
  printf '%s *%s\n' "$expected_hash" "$1" | "$hash_command" --check --status
}

download() {
  local url=$1 destination=$2
  curl --fail --location --silent --show-error \
    --proto '=https' --proto-redir '=https' \
    --connect-timeout 10 --max-time 30 --retry 2 --retry-max-time 60 --retry-connrefused \
    --write-out '%{http_code}' --output "$destination" "$url"
}

if [[ -f "$executable" ]] && verify_hash "$executable"; then
  echo "Using verified cached $asset from vcpkg release $release."
else
  if [[ -f "$executable" ]]; then
    echo "Cached $asset failed checksum verification. Downloading a fresh copy." >&2
    rm -f -- "$executable"
  fi

  partial="$executable.part"
  trap 'rm -f -- "$partial"' EXIT

  release_url="https://github.com/microsoft/vcpkg-tool/releases/download/$release/$asset"
  echo "Downloading $asset from vcpkg release $release."
  # Stagger cache misses across jobs before curl's bounded backoff.
  sleep "$((RANDOM % 3))"
  download_exit=0
  http_status=$(download "$release_url" "$partial") || download_exit=$?
  if (( download_exit != 0 )); then
    if [[ "$http_status" != 618 ]]; then
      exit "$download_exit"
    fi
    # GitHub release assets can return 618 for an expired signed redirect.
    echo "GitHub release asset returned HTTP 618. Requesting a fresh redirect." >&2
    download "$release_url?ci_retry=$RANDOM-$RANDOM" "$partial" >/dev/null
  fi

  if ! verify_hash "$partial"; then
    echo "Checksum verification failed for $asset from vcpkg release $release." >&2
    exit 1
  fi

  mv -f -- "$partial" "$executable"
fi

chmod +x "$executable"
"$executable" version --disable-metrics
