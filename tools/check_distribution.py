"""Audit release payloads on Windows with x64 CPython 3.11/3.12. Pass --write to create SHA256SUMS."""

import argparse
import hashlib
import io
from pathlib import Path
import re
import runpy
import stat
import struct
import subprocess
import tarfile
import tempfile
import tomllib
import zipfile


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = tomllib.loads((ROOT / 'Cargo.toml').read_text('utf-8'))
VERSION = MANIFEST['package']['version']
BASE = f'xiyiml-{VERSION}'
WINDOWS = f'{BASE}-windows-x86_64'
LINUX = f'{BASE}-linux-x86_64'
DEB_VERSION = VERSION.replace('-', '~', 1) + '-1'
DEB = f'xiyiml_{DEB_VERSION.replace("~", ".")}_amd64.deb'
FULL_FASHION = 'xiyiml-fashion-mnist-idx.zip'
FILES = {'LICENSE', f'{BASE}-source.zip', f'{BASE}-examples.zip', f'{BASE}.crate', f'{WINDOWS}.exe',
         f'{WINDOWS}.msi', f'{WINDOWS}-portable.zip', LINUX, f'{LINUX}.tar.gz', DEB, FULL_FASHION}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def inventory(actual, expected, label):
    actual, expected = set(actual), set(expected)
    unexpected = actual - expected
    missing = expected - actual
    require(not missing and not unexpected,
            f'{label}: missing {sorted(missing)}, unexpected {sorted(unexpected)}')


def compare_files(files, expected, label):
    inventory(files, expected, label)
    for name, content in expected.items():
        require(files[name] == content, f'{label}: content differs for {name}')


def zip_files(path):
    files = {}
    with zipfile.ZipFile(path) as z:
        for entry in z.infolist():
            mode = stat.S_IFMT(entry.external_attr >> 16)
            require(not entry.is_dir() and mode in (0, stat.S_IFREG)
                    and entry.filename not in files, f'{path.name}: invalid entry {entry.filename}')
            files[entry.filename] = z.read(entry)
    return files


def tar_files(archive, directories, executable=None):
    files = {}
    seen = set()
    for member in archive:
        name = member.name.removeprefix('./')
        require(name not in seen, f'duplicate tar entry {name}')
        seen.add(name)
        if member.isdir():
            require(name in directories, f'unexpected directory {name}')
        else:
            require(member.isfile(), f'unexpected type for {name}')
            if name == executable:
                require(member.mode & 0o111 == 0o111, f'{name} lacks execute permission')
            files[name] = archive.extractfile(member).read()
    return files


def check_deb(path, binary, license_text):
    members = {}
    with path.open('rb') as stream:
        require(stream.read(8) == b'!<arch>\n', 'invalid Debian ar header')
        while header := stream.read(60):
            require(len(header) == 60 and header[58:] == b'`\n', 'invalid ar member header')
            name = header[:16].decode('ascii').strip().rstrip('/')
            require(name not in members, f'duplicate ar member {name}')
            length = int(header[48:58])
            members[name] = stream.read(length)
            require(len(members[name]) == length, f'short ar member {name}')
            if length % 2:
                require(stream.read(1) == b'\n', 'invalid ar padding')
    inventory(members, {'debian-binary', 'control.tar.xz', 'data.tar.xz'}, 'Debian ar')
    require(members['debian-binary'] == b'2.0\n', 'invalid Debian package version')
    with tarfile.open(fileobj=io.BytesIO(members['control.tar.xz']), mode='r:xz') as tar:
        control = tar_files(tar, {'.'})
    inventory(control, {'control'}, 'Debian control')
    fields = dict(line.split(': ', 1) for line in control['control'].decode().splitlines()
                  if line and not line.startswith(' '))
    for key, expected in [('Package', 'xiyiml'), ('Architecture', 'amd64'), ('Version', DEB_VERSION)]:
        require(fields.get(key) == expected, f'unexpected Debian {key}')
    dirs = {'.', 'usr', 'usr/bin', 'usr/share', 'usr/share/doc', 'usr/share/doc/xiyiml'}
    with tarfile.open(fileobj=io.BytesIO(members['data.tar.xz']), mode='r:xz') as tar:
        files = tar_files(tar, dirs, 'usr/bin/xiyiml')
    compare_files(files, {'usr/bin/xiyiml': binary, 'usr/share/doc/xiyiml/copyright': license_text}, 'Debian payload')


def check_linux(directory, license_text):
    binary = (directory / LINUX).read_bytes()
    require(binary[:6] == b'\x7fELF\x02\x01' and struct.unpack_from('<H', binary, 18)[0] == 62,
            'expected ELF64 little-endian x86-64')
    phoff = struct.unpack_from('<Q', binary, 32)[0]
    size, count = struct.unpack_from('<HH', binary, 54)
    for index in range(count):
        typ, _, offset, _, _, length = struct.unpack_from('<IIQQQQ', binary, phoff + index * size)
        require(typ != 3, 'Linux binary has a dynamic interpreter')
        if typ == 2:
            for pos in range(offset, offset + length, 16):
                tag = struct.unpack_from('<q', binary, pos)[0]
                if tag == 0:
                    break
                require(tag != 1, 'Linux binary has a shared-library dependency')
    with tarfile.open(directory / f'{LINUX}.tar.gz', 'r:gz') as tar:
        files = tar_files(tar, {LINUX}, f'{LINUX}/xiyiml')
    compare_files(files, {f'{LINUX}/xiyiml': binary, f'{LINUX}/LICENSE': license_text}, 'portable tar')
    check_deb(directory / DEB, binary, license_text)


PACKAGING = runpy.run_path(str(ROOT / "packaging/source.py"))


def check_app(exe, dest):
    subprocess.run([exe, 'new', dest], check=True)
    lib = 'vendor/xiyiml/'
    sources = {lib + name: path for name, path in PACKAGING['sdk_sources']().items()}
    sources['rust-toolchain.toml'] = ROOT / 'rust-toolchain.toml'
    for name in ['main.rs', 'model.rs']:
        sources[f'src/{name}'] = ROOT / 'cli/template' / name
    inventory((p.relative_to(dest).as_posix() for p in dest.rglob('*') if p.is_file()),
              set(sources) | {'Cargo.toml', lib + 'Cargo.toml'}, 'generated app')
    for name, path in sources.items():
        require((dest / name).read_bytes() == path.read_bytes(), f'generated app differs: {name}')
    app = tomllib.loads((dest / 'Cargo.toml').read_text('utf-8'))
    sdk = tomllib.loads((dest / lib / 'Cargo.toml').read_text('utf-8'))
    require(app['dependencies'] == {'xiyiml': {'path': lib.rstrip('/'), 'version': '=' + VERSION}},
            'invalid generated app dependency')
    for key in ['name', 'version', 'rust-version', 'edition', 'license', 'description']:
        require(sdk['package'][key] == MANIFEST['package'][key], f'generated SDK differs: {key}')


def check_windows(directory, license_text):
    import msilib

    exe = directory / f'{WINDOWS}.exe'
    verify_imports = runpy.run_path(str(ROOT / 'packaging/windows/build.py'))['verify_pe']
    verify_imports(exe)
    binary = exe.read_bytes()
    offset = struct.unpack_from('<I', binary, 0x3c)[0]
    require(binary[:2] == b'MZ' and binary[offset:offset+6] == b'PE\0\0\x64\x86'
            and struct.unpack_from('<H', binary, offset + 24)[0] == 0x20b, 'expected PE32+ AMD64')
    payload = {'xiyiml.exe': binary, 'LICENSE': license_text}
    compare_files(zip_files(directory / f'{WINDOWS}-portable.zip'), payload, 'portable ZIP')
    msi = directory / f'{WINDOWS}.msi'
    db = msilib.OpenDatabase(str(msi), msilib.MSIDBOPEN_READONLY)
    try:
        view = db.OpenView('SELECT `FileName`, `FileSize` FROM `File`')
        view.Execute(None)
        rows = []
        while record := view.Fetch():
            rows.append((record.GetString(1), record.GetInteger(2)))
        view.Close()
        require(sorted(rows) == sorted((n, len(v)) for n, v in payload.items()), 'invalid MSI File table')
        platform = db.GetSummaryInformation(0).GetProperty(msilib.PID_TEMPLATE).split(b';')[0]
        require(platform == b'x64', 'expected x64 MSI')
    finally:
        db.Close()
    with tempfile.TemporaryDirectory(prefix='xiyiml-audit-') as temp:
        image = Path(temp) / 'image'
        image.mkdir()
        subprocess.run(['msiexec.exe', '/a', str(msi), '/qn', 'TARGETDIR=' + str(image)], check=True)
        files = {p.relative_to(image).as_posix(): p for p in image.rglob('*') if p.is_file()}
        inventory(files, {msi.name, 'Programs/XiyiML/xiyiml.exe', 'Programs/XiyiML/LICENSE'}, 'MSI image')
        for name, content in payload.items():
            require(files['Programs/XiyiML/' + name].read_bytes() == content, f'MSI differs: {name}')
        installed = files['Programs/XiyiML/xiyiml.exe']
        require(subprocess.check_output([installed, '--version'], encoding='utf-8').strip()
                == f'XiyiML {VERSION}', 'incorrect CLI version')
        check_app(installed, Path(temp) / 'app')


def check_source(directory):
    compare_files(zip_files(directory / f'{BASE}-examples.zip'),
                  {f'{BASE}-examples/{n}': b for n, b in PACKAGING['example_files']().items()}, 'examples ZIP')
    expected = {f'{BASE}/{name}': (ROOT / name).read_bytes() for name in PACKAGING['source_files']()}
    compare_files(zip_files(directory / f'{BASE}-source.zip'), expected, 'source ZIP')
    PACKAGING['verify_crate'](directory / f'{BASE}.crate')
    for name in ['README.md', 'README.en.md']:
        guide = (ROOT / name).read_text('utf-8')
        require(not re.search(r'(?i)\bneuroforge\b|\b0\.28\b', guide), f'outdated {name}')
        for token in [VERSION, 'cargo run', 'cli/Cargo.toml', 'SafeTensors', 'demo train',
                      'demo predict', 'inspect', 'SHA256SUMS']:
            require(token in guide, f'{name} lacks {token}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path, nargs='?', default=ROOT / 'artifacts/distribution' / VERSION)
    parser.add_argument('--write', action='store_true')
    args = parser.parse_args()
    directory = args.directory.resolve()
    inventory((p.name for p in directory.iterdir() if p.name != 'SHA256SUMS'), FILES, 'release directory')
    license_text = runpy.run_path(str(ROOT / 'packaging/source.py'))['distribution_license']()
    require((directory / 'LICENSE').read_bytes() == license_text, 'standalone license differs')
    check_source(directory)
    check_linux(directory, license_text)
    check_windows(directory, license_text)
    with zipfile.ZipFile(directory / FULL_FASHION) as archive:
        names = {'train-images-idx3-ubyte', 'train-labels-idx1-ubyte',
                 't10k-images-idx3-ubyte', 't10k-labels-idx1-ubyte', 'SOURCE.txt', 'LICENSE'}
        inventory(archive.namelist(), names, 'full Fashion-MNIST')
        require(archive.testzip() is None, 'Fashion-MNIST ZIP CRC differs')
        for split, count in [('train', 60_000), ('t10k', 10_000)]:
            images = archive.read(split + '-images-idx3-ubyte')
            labels = archive.read(split + '-labels-idx1-ubyte')
            require(struct.unpack_from('>4I', images) == (2051, count, 28, 28)
                    and len(images) == 16 + count * 784, 'invalid Fashion-MNIST images')
            require(struct.unpack_from('>2I', labels) == (2049, count)
                    and len(labels) == 8 + count and max(labels[8:]) == 9, 'invalid Fashion-MNIST targets')
    checksums = ''.join(f'{hashlib.sha256((directory / name).read_bytes()).hexdigest()}  {name}\n'
                        for name in sorted(FILES)).encode('ascii')
    manifest = directory / 'SHA256SUMS'
    if args.write:
        manifest.write_bytes(checksums)
    else:
        require(manifest.read_bytes() == checksums, 'SHA256SUMS differs')
    print(f'Validated {len(FILES)} release files and SHA256SUMS for {VERSION}.')


if __name__ == '__main__':
    main()
