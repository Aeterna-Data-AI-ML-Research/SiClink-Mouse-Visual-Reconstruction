#!/usr/bin/env python3
import json, os, signal, subprocess, time
from datetime import datetime, timezone, timedelta
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'runs'/'overnight_bci_40plus_2026-11-26'
PYBIN='/Users/mz/.venvs/siclink/bin/python'
DEADLINE=datetime.fromisoformat((RUN/'launch.json').read_text().split('"deadline_local": "')[1].split('"')[0])
HEART=300
queue=[
 ('C_temporal_bin_cpu_f0',['scripts/run_d5_temporal_bin_cpu_f0.py'],7200),
 ('B_d2b_session_residual_f0',['scripts/run_d2b_session_residual_f0.py'],5400),
 ('A2_d4_diag_vs_lw_matched',['scripts/run_d4b_diag_vs_lw_f0.py'],7200),
]
def hb(active, nxt, done):
    obj={'run_id':'overnight_bci_40plus_2026-11-26','pid':os.getpid(),'role':'tail_after_A',
         'active_experiment':active,'next_action':nxt,'completed':done,
         'heartbeat_at':datetime.now().astimezone().isoformat(timespec='seconds'),
         'seconds_to_deadline':max(0,int((DEADLINE-datetime.now().astimezone()).total_seconds())),
         'codex_status':'REVIEW_01_COMPLETED','codex_thread_id':'01a21972-7115-7132-9448-4a979613795c'}
    (RUN/'heartbeat.json').write_text(json.dumps(obj,indent=2))
    with (RUN/'heartbeat.log').open('a') as f: f.write(f"{obj['heartbeat_at']} exp={active} next={nxt} left={obj['seconds_to_deadline']}\n")

# Wait for A
a_sum=ROOT/'runs'/'d4_encoding_map_f0'/'summary.json'
print('waiting for A', a_sum)
while not a_sum.exists():
    hb('A_d4_encoding_map_f0','wait_A',[])
    time.sleep(30)
    if datetime.now().astimezone()>DEADLINE-timedelta(minutes=45):
        print('deadline reserve'); break
print('A done')
done=[{'id':'A_d4_encoding_map_f0','summary':json.loads(a_sum.read_text())}]
# Kill original controller if still waiting to start B
for line in os.popen("pgrep -fl 'run_overnight_bci_40plus_2026-11-26.py'").read().splitlines():
    if 'tail_after' in line: continue
    pid=int(line.split()[0])
    if pid!=os.getpid():
        try: os.kill(pid, signal.SIGTERM); print('killed controller',pid)
        except ProcessLookupError: pass

for eid, args, timeout in queue:
    rem=(DEADLINE-datetime.now().astimezone()).total_seconds()
    if rem<2700:
        hb(None,'deadline_reserve',done); break
    hb(eid,f'run_{eid}',done)
    log=RUN/'logs'/f'{eid}.log'
    log.parent.mkdir(parents=True, exist_ok=True)
    t0=time.time()
    with log.open('w') as f:
        p=subprocess.Popen([PYBIN,'-u',*args], cwd=str(ROOT), env={**os.environ,'PYTHONPATH':str(ROOT),'MPLBACKEND':'Agg','COPYFILE_DISABLE':'1'}, stdout=f, stderr=subprocess.STDOUT)
        while True:
            try:
                p.wait(timeout=HEART); break
            except subprocess.TimeoutExpired:
                hb(eid,f'waiting_{eid}',done)
                if time.time()-t0>timeout:
                    p.terminate(); p.wait(30); break
    rec={'id':eid,'exit_code':p.returncode,'elapsed_s':time.time()-t0}
    # attach summary if exists
    for sp in [ROOT/'runs'/'d5_temporal_bin_cpu_f0'/'summary.json', ROOT/'runs'/'d2b_session_residual_f0'/'summary.json', ROOT/'runs'/'d4b_diag_vs_lw_f0'/'summary.json']:
        if sp.exists() and any(x in str(sp) for x in eid.split('_')[1:3]):
            try: rec['summary']=json.loads(sp.read_text())
            except Exception: pass
    # better mapping
    smap={'C_temporal_bin_cpu_f0':ROOT/'runs'/'d5_temporal_bin_cpu_f0'/'summary.json','B_d2b_session_residual_f0':ROOT/'runs'/'d2b_session_residual_f0'/'summary.json','A2_d4_diag_vs_lw_matched':ROOT/'runs'/'d4b_diag_vs_lw_f0'/'summary.json'}
    if smap[eid].exists():
        rec['summary']=json.loads(smap[eid].read_text())
    done.append(rec)
    (RUN/'state.json').write_text(json.dumps({'completed':done,'codex_status':'REVIEW_01_COMPLETED'},indent=2,default=str))
hb(None,'tail_complete',done)
print('TAIL_DONE', len(done))
