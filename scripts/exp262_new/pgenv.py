"""EXP265: more pictures from the building programs (programs.py to programs5.py) without changing them: environment variables
PG_SEEDS=a:b  seeds a..b-1 instead of the first ones (new pictures), PG_ONLY=i,j  only these programs (numbers inside the file), PG_OUT=_x  suffix of the output file (and no overview picture)."""
import os
def progs(PROG): return [int(v) for v in os.environ['PG_ONLY'].split(',')] if os.environ.get('PG_ONLY') else range(len(PROG))
def seeds(n): return range(*map(int, os.environ['PG_SEEDS'].split(':'))) if os.environ.get('PG_SEEDS') else range(n)
OUT = os.environ.get('PG_OUT', '')
