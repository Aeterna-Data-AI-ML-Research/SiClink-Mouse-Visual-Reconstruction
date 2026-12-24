"""Read-only audit of team submission metadata, with no downloads or modifications."""
from kaggle import api
import json
from pathlib import Path
c="siclink-mouse-visual-reconstruction-bci-challenge"
rows=[{k:str(getattr(s,k)) for k in ('ref','file_name','total_bytes','date','public_score','status','description')} for s in api.competition_submissions(c) if s.ref in (59728728,59720844,59626124)]
assert any(r['public_score']=='59.31402' for r in rows)
print(rows)
Path('runs/exp216_220/submission_metadata.json').write_text(json.dumps(rows,indent=2))
