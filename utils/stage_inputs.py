#!/usr/bin/env python3
"""Check/stage researcher-supplied files without changing scientific scripts.

Run from any directory: python utils/stage_inputs.py [--stage] [--force]
By default only check; with --stage, copy source data into paths expected by
original Rmd/notebook code. Never overwrite a different existing file unless
--force is explicitly passed. Source data stay in ignored data/.
"""
import argparse
import csv
import filecmp
from pathlib import Path
from shutil import copy2

ROOT = Path(__file__).resolve().parents[1]
BASE = Path('intermediate/metabolomics/included')
PAPER = BASE / 'paper'
FILES = {
    'fecal_metabolites_filtered_nodrug_impute_with_diet.tsv': BASE,
    'fecal_metabolites_anno.tsv': BASE,
    'plasma_metabolites_filtered_nodrug_impute_with_diet.tsv': BASE,
    'plasma_metabolites_anno.tsv': BASE,
    'bootstrap_SEM_data.RData': PAPER,
    'WGCNA_cluster_name.xlsx': PAPER,
}
for _mod in (2, 17, 7, 25):
    for _kind in ('nodes', 'edges'):
        FILES[f'plasma_module{_mod}_{_kind}_raw.tsv'] = PAPER


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', action='store_true', help='Copy data/ inputs into unchanged code paths')
    p.add_argument('--force', action='store_true', help='Explicitly overwrite different existing staged files')
    args = p.parse_args()
    missing = [x for x in FILES if not (ROOT / 'data' / x).is_file()]
    print(f'Found {len(FILES)-len(missing)}/{len(FILES)} required starting files in data/')
    for name in missing:
        print('MISSING', name)
    if missing:
        print('Input list is based on static code review; review REVIEW_REQUIRED.md for caveats.')
        return 2
    if not args.stage:
        print('All sources present. To populate legacy code paths, rerun with --stage.')
        return 0
    conflicts=[]
    for name, subdir in FILES.items():
        src = ROOT / 'data' / name
        dst = ROOT / subdir / name
        if dst.exists() and not filecmp.cmp(src,dst,shallow=False) and not args.force:
            conflicts.append(str(dst.relative_to(ROOT)))
    if conflicts:
        print('Refusing to overwrite existing different files:', ', '.join(conflicts))
        print('Review them first, then pass --force only if replacement is intended.')
        return 3
    count=0
    for name, subdir in FILES.items():
        src = ROOT / 'data' / name
        dst = ROOT / subdir / name
        dst.parent.mkdir(parents=True,exist_ok=True)
        if dst.exists() and filecmp.cmp(src,dst,shallow=False):
            continue
        copy2(src,dst);count += 1
    print(f'Staged {count} file(s); unchanged code paths are now available.')
    return 0


if __name__=='__main__':
    raise SystemExit(main())
