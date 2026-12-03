"""Stage the original CPU metric and submission adapter in the experiment cache."""
from pathlib import Path
import shutil
from zipfile import ZipFile

cache=Path('.cache_tmp/exp100_safe')
for d in (cache/'tmp',Path('runs/exp100_safe_floor'),Path('submissions/exp100_safe_floor')):
    d.mkdir(parents=True,exist_ok=True)
prefix='participant_package_en/participant_package_en/'
with ZipFile('data/raw/siclink-mouse-visual-reconstruction-bci-challenge.zip') as z:
    for name in z.namelist():
        if name.startswith(prefix+'src/') and name.endswith('.py'):
            dst=cache/'official'/name[len(prefix):]
        elif name.startswith('kaggle_submission_adapter/') and Path(name).name in ('sample_submission.csv','convert_to_kaggle.py'):
            dst=cache/'verifier_root'/Path(name).name
        else:
            continue
        dst.parent.mkdir(exist_ok=True,parents=True)
        dst.write_bytes(z.read(name))
for name in ('scripts/verify_kaggle_package.py','configs/paths.yaml','runs/exp03_inductive/metrics.json'):
    dst=cache/'verifier_root'/name
    dst.parent.mkdir(exist_ok=True,parents=True)
    shutil.copyfile(name,dst)

