#!/usr/bin/env bash
# Build the astream image for this host.
#
#   docker/build.sh            # x86 dev/CI image (astream:test)
#   docker/build.sh --tag foo  # explicit tag
#
# There is deliberately only one image: audio decode is CPU-only, so there is
# no hardware-codec matrix and no per-platform variant to pick between.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(dirname "$here")"
tag="astream:test"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --tag) tag="$2"; shift 2 ;;
        -h|--help) sed -n '2,10p' "${BASH_SOURCE[0]}"; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done

echo "building $tag from $root"
docker build -f "$here/Dockerfile.test" -t "$tag" "$root"

echo
echo "run the suite:    docker run --rm $tag"
echo "synthetic RTSP:   docker compose -f docker/docker-compose.test.yaml up -d mediamtx source-audio"
