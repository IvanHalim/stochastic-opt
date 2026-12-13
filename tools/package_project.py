"""Package the lab's source and compact evidence, and verify every archived byte."""
import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
FILES = (
    '.gitattributes', '.gitignore', '.github/workflows/ci.yml', 'LICENSE', 'pyproject.toml',
    'README.md', 'IMPROVEMENT_REPORT.md', 'IMPLEMENTATION_STATUS.md', 'VALIDATION.md',
    'Build_Stochastic_Opt_Step_by_Step.ipynb', 'Stochastic_Opt_Demo.html',
    'examples/synthetic_returns.csv', 'configs/fast.json', 'configs/long.json',
    'notebooks/README.md', 'stochastic_opt/web/index.html', 'benchmarks/experiments/summary.csv',
    'benchmarks/portfolio_pairs.csv', 'benchmarks/reproducibility.json', 'benchmarks/test_validation.json',
    'benchmarks/notebook_validation.json', 'benchmarks/package_validation.json',
    'benchmarks/browser_validation.json', 'benchmarks/cli_validation.json', 'benchmarks/study_validation.json',
    'benchmarks/baseline/original_summary.csv', 'benchmarks/baseline/original_reproducibility.json',
    'benchmarks/baseline/reproduced.json', 'benchmarks/baseline/cli.json', 'benchmarks/baseline/validation.json',
    'benchmarks/procurement/generalization.svg', 'benchmarks/procurement/fast/summary.json', 'benchmarks/procurement/fast/replications.csv',
    'benchmarks/procurement/long/summary.json', 'benchmarks/procurement/long/replications.csv',
)
PATTERNS = ('stochastic_opt/*.py', 'stochastic_opt/applications/*.py', 'tests/test_*.py',
            'tools/*.py', 'notebooks/*.ipynb')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT/'dist/stochastic-opt-lab.zip')
    output = parser.parse_args().out.resolve()
    paths = [ROOT / name for name in FILES]
    for pattern in PATTERNS:
        paths.extend(ROOT.glob(pattern))
    members = {}
    for path in sorted(paths):
        if path.is_symlink() or not path.is_file() or ROOT not in path.resolve().parents:
            raise ValueError(f'missing or nonregular release input {path}')
        members[path.relative_to(ROOT).as_posix()] = path.read_bytes()
    checksums = ''.join(f'{hashlib.sha256(data).hexdigest()}  {name}\n' for name, data in members.items())
    members['SHA256SUMS'] = checksums.encode()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        candidate = Path(temp)/'release.zip'
        with ZipFile(candidate, 'w') as archive:
            for name, data in members.items():
                info = ZipInfo('stochastic-opt/'+name, date_time=(1980,1,1,0,0,0))
                info.external_attr = 0o100644 << 16
                info.compress_type = ZIP_DEFLATED
                archive.writestr(info, data)
        with ZipFile(candidate) as archive:
            if archive.testzip() is not None or len(archive.namelist()) != len(members):
                raise ValueError('archive integrity check failed')
            for name, data in members.items():
                if archive.read('stochastic-opt/'+name) != data:
                    raise ValueError(f'archive content differs for {name}')
        (ROOT/'SHA256SUMS').write_bytes(members['SHA256SUMS'])
        candidate.replace(output)
    print(f'{output} ({len(members)} files, {output.stat().st_size} bytes)')
    print(f'SHA-256 {hashlib.sha256(output.read_bytes()).hexdigest()}')


if __name__ == '__main__':
    main()
