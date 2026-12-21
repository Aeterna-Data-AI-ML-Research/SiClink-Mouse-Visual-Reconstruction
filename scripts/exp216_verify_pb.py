"""Offline audit only. No prediction data is passed to experiments."""
import base64,csv,json,zipfile,io,hashlib
from pathlib import Path
from PIL import Image
from siclink.paths import ALLOW_KAGGLE_SUBMIT
assert ALLOW_KAGGLE_SUBMIT is False
out=Path("runs/exp216_220")
folder=Path(".cache_tmp/exp216_220/provenance_only")
folder.mkdir(parents=True,exist_ok=True)
if not list(folder.glob("59728728.raw")):
    from kaggle import api
    api.competition_download_submission(59728728,path=str(folder),quiet=True)
p,=[x for x in folder.glob("59728728.raw") if not x.name.startswith('.')]
assert p.stat().st_size==42651188
def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()
expected="6677a1a196ee817aa749ad5705705502f651f0c31c4dd8fa00b9c083188db07e"
with zipfile.ZipFile(p) as z:
    name,=[n for n in z.namelist() if n.endswith('.csv')]
    ids=set()
    digest=hashlib.sha256()
    for row in csv.DictReader(io.TextIOWrapper(z.open(name),encoding='utf-8-sig')):
        im=Image.open(io.BytesIO(base64.b64decode(row['prediction'])))
        assert im.size==(64,64) and im.mode=='L'
        digest.update(im.tobytes())
        ids.add(row['sample_id'])
    assert len(ids)==30200
a=dict(team_zip_sha256=sha(p),team_pixel_sha256=digest.hexdigest(),published_pixel_sha256=expected,identical=digest.hexdigest()==expected,n_ids=len(ids))
print(a)
(out/'provenance.json').write_text(json.dumps(a,indent=2))
