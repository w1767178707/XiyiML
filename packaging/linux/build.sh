#!/bin/sh
set -eu

if [ "$#" -ne 1 ]; then
    echo "Usage: sh packaging/linux/build.sh OUTPUT_DIRECTORY" >&2
    exit 2
fi

export LC_ALL=C
export SOURCE_DATE_EPOCH="${SOURCE_DATE_EPOCH:-0}"
umask 022
root=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
mkdir -p -- "$1"
out=$(CDPATH= cd -- "$1" && pwd)
stage=$(mktemp -d "$out/.linux-build.XXXXXX")
trap 'rm -rf -- "$stage"' EXIT
cd "$root"

manifest=cli/Cargo.toml
version=$(python3 -c 'import tomllib; print(tomllib.load(open("Cargo.toml", "rb"))["package"]["version"])')
target=x86_64-unknown-linux-musl
build_dir=${CARGO_TARGET_DIR:-"$root/target"}
cargo build --manifest-path "$manifest" --release --locked --offline --target "$target" --target-dir "$build_dir"
binary=$build_dir/$target/release/xiyiml
readelf -lWd "$binary" > "$stage/elf"
if grep -Eq 'INTERP|\(NEEDED\)' "$stage/elf"; then
    echo "Expected a static Linux executable." >&2
    exit 1
fi

base=xiyiml-$version-linux-x86_64
mkdir -p "$stage/portable/$base"
install -m 0755 "$binary" "$stage/portable/$base/xiyiml"
"$binary" --license > "$stage/portable/$base/LICENSE"
tar --sort=name --owner=0 --group=0 --numeric-owner --mtime="@$SOURCE_DATE_EPOCH" \
    -cf "$stage/portable.tar" -C "$stage/portable" "$base"
gzip -n -c "$stage/portable.tar" > "$stage/$base.tar.gz"

deb_version=$(printf '%s' "$version" | sed 's/-/~/')-1
deb=xiyiml_${deb_version}_amd64.deb
pkg=$stage/debian
mkdir -p "$pkg/DEBIAN" "$pkg/usr/bin" "$pkg/usr/share/doc/xiyiml"
install -m 0755 "$binary" "$pkg/usr/bin/xiyiml"
install -m 0644 "$stage/portable/$base/LICENSE" "$pkg/usr/share/doc/xiyiml/copyright"
cat > "$pkg/DEBIAN/control" <<EOF
Package: xiyiml
Version: $deb_version
Architecture: amd64
Installed-Size: $(du -sk "$pkg/usr" | cut -f1)
Section: science
Priority: optional
Maintainer: ${DEB_MAINTAINER:-XiyiML}
Description: XiyiML CPU artificial intelligence research framework
 Create offline Rust projects and inspect SafeTensors model weights.
EOF
find "$pkg" -exec touch -d "@$SOURCE_DATE_EPOCH" {} +
dpkg-deb --root-owner-group -Zxz --build "$pkg" "$stage/$deb"

mv -f -- "$stage/portable/$base/xiyiml" "$out/$base"
mv -f -- "$stage/$base.tar.gz" "$out/"
mv -f -- "$stage/$deb" "$out/$(printf '%s' "$deb" | tr '~' '.')"
