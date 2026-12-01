"""Bounded local experiment queue. Each invocation supervises one compute lane."""
import argparse
import datetime as dt
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
RUNS=ROOT/'runs'
HOME_RUN=RUNS/'exp32_overnight'
END=dt.datetime(2026,12,1,3,46,31,tzinfo=dt.timezone.utc).timestamp()
PYTHON=sys.executable


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')


def event(s):
    print(now(),s,flush=True)


def launch(cmd,log):
    """Run only repo-local validation or training, kill the process group at the deadline."""
    if time.time()>=END-60:
        return False
    log.parent.mkdir(parents=True,exist_ok=True)
    event('start '+log.name)
    with log.open('a') as handle:
        child=subprocess.Popen([PYTHON,'-u',*cmd],cwd=ROOT,stdout=handle,stderr=subprocess.STDOUT,
                               start_new_session=True)
        try:
            child.wait(timeout=max(1,END-time.time()-15))
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            os.killpg(child.pid,signal.SIGTERM)
            try:
                child.wait(timeout=8)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid,signal.SIGKILL)
                child.wait()
            event('deadline/interrupted '+log.name)
            return False
    event(f'end {log.name} status={child.returncode}')
    if child.returncode:
        raise RuntimeError(log.read_text()[-2000:])
    return True


def wait_path(path):
    while time.time()<END-60:
        if path.exists():
            return True
        time.sleep(15)
    return False


def rates(fold,seed,prior,epoch):
    return RUNS/('exp32_spatial_prior' if prior else 'exp32_spatial')/f'f{fold}_s{seed}'/f'rates_e{epoch}.npy'


def train(fold,seed,prior):
    if rates(fold,seed,prior,180).exists():
        return True
    cmd=['scripts/train_exp32_spatial.py','--fold',str(fold),'--seed',str(seed),'--epochs','180']
    if prior:
        cmd.append('--prior')
    return launch(cmd,HOME_RUN/f'gpu_{fold}_{seed}_{int(prior)}.log')


def evaluate(folds,tasks,arms,out,tag,extra=()):
    cmd=['scripts/run_exp32_overnight.py','--folds',*map(str,folds),'--arms',*arms,'--tasks',*tasks,
         '--out',out,*extra]
    if 'base' not in arms:
        cmd+=['--baselines','auto']
    return launch(cmd,HOME_RUN/(tag+'.log'))


def discovery_jobs():
    # Families are fixed before confirmation. Run one family at a time to bound CPU use.
    return [
        (['t2'],['transport','transport_full'],'exp32_transport'),
        (['t1','t2','t3'],['local'],'exp32_local'),
        (['t1','t2','t3'],['edge','patch'],'exp32_edges'),
        (['t3'],['rank8'],'exp32_rank8'),
    ]


def gpu():
    if not wait_path(rates(0,32,False,180)):
        return
    for prior,seed in [(False,32),(True,32),(False,33),(True,33)]:
        for f in (0,1):
            if not train(f,seed,prior):
                return
    (HOME_RUN/'gpu_discovery_done').touch()


def cpu():
    if not wait_path(RUNS/'exp32_closed'/'t3_base_f1.json') or not wait_path(HOME_RUN/'t1_base_f1.json'):
        return
    for tasks,arms,out in discovery_jobs():
        if not evaluate([0,1],tasks,arms,out,'disc_'+out):
            return
    (HOME_RUN/'cpu_discovery_done').touch()


def neural():
    for f in (0,1):
        if not wait_path(RUNS/'exp32_closed'/f't3_base_f{f}.json') or not wait_path(HOME_RUN/f't1_base_f{f}.json'):
            return
    if not wait_path(RUNS/'exp32_neural_eval'/'t3_spatial_e30_b0.5_s32_f0.json'):
        return
    for prior,epoch,seeds in [(False,30,[32]),(False,90,[32]),(True,90,[32]),(False,180,[32,33]),(True,180,[32,33])]:
        for f in (0,1):
            if not all(wait_path(rates(f,s,prior,epoch)) for s in seeds):
                return
        extra=['--epoch',str(epoch),'--seeds',*map(str,seeds)]
        if prior:
            extra.append('--prior')
        if not evaluate([0,1],['t1','t2','t3'],['spatial'],'exp32_neural_eval',
                        f'neval_{int(prior)}_{epoch}_{len(seeds)}',extra):
            return
    (HOME_RUN/'neural_discovery_done').touch()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('lane',choices=['gpu','cpu','neural'])
    args=parser.parse_args()
    dict(gpu=gpu,cpu=cpu,neural=neural)[args.lane]()
