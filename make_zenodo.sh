#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

version=$(sed -nE 's/^version *= *"([0-9][0-9A-Za-z.+_-]*)"$/\1/p' pyproject.toml)
name="tlemmas-enumeration-testbench-${version:?Missing project version in pyproject.toml}"
mkdir -p dist
tmp=$(mktemp -d /var/tmp/zenodo.XXXXXXXX)
trap 'rm -rf -- "$tmp"' EXIT

archive() {
  local kind=$1 file
  local stage="$tmp/$kind"
  mkdir -p "$stage/$name"
  while IFS= read -r -d '' file; do
    if [[ ! -f $file || -L $file ]]; then
      echo "Expected regular file: $file" >&2
      exit 1
    fi
    printf '%s\0' "$file"
  done | xargs -0 cp --parents -t "$stage/$name" --
  (cd "$stage" && zip -1q -r -D -T "$name-$kind.zip" "$name")
}

git ls-files -z --error-unmatch -- README.md config.yaml.example plot.sh pyproject.toml uv.lock \
  'scripts/*.py' | archive source
git ls-files -z --error-unmatch -- 'data/*.smt2' | archive data
find results \( -name tlemmas.smt2 -o -name logs.json -o -name errors.json \) -print0 | archive results
mv "$tmp"/*/*.zip dist/
