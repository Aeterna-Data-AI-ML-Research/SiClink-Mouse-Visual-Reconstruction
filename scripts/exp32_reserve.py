"""Freeze discovery by 01:35 UTC, giving reserve scoring at least two hours."""
import datetime as dt
import json
import time
from scripts.confirm_exp32 import execute, select
from scripts.exp32_final_report import summarize
from scripts.supervise_exp32 import HOME_RUN, RUNS, event


def main():
    cutoff = dt.datetime(2026,12,1,1,35,tzinfo=dt.timezone.utc).timestamp()
    required = [HOME_RUN/'followup_done', HOME_RUN/'state_done', RUNS/'exp32_refined'/'t3_predictive_f1.json', RUNS/'exp32_refined'/'t3_predictive_mix_f1.json']
    required.extend([
        RUNS/'exp32_refined'/'t3_posterior_parts_f1.json',
        RUNS/'exp32_state'/'t3_latency_gauss_f1.json',
        RUNS/'exp32_refined'/'t2_day_mixture_f1.json',
        RUNS/'exp32_refined'/'t3_gaussian_only_f1.json',
    ])
    while time.time()<cutoff and not all(p.exists() for p in required):
        time.sleep(15)
    frozen=HOME_RUN/'frozen_plan.json'
    if not frozen.exists():
        plan=select()
        with frozen.open('x') as f:
            json.dump(plan,f,indent=2)
    event('policy frozen')
    execute(json.loads(frozen.read_text()))
    if (HOME_RUN/'frozen_scores.json').exists():
        summarize()
        event('reserve report complete')


if __name__=='__main__':
    main()
