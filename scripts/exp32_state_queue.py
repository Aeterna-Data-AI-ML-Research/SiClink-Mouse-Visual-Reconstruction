from scripts.supervise_exp32 import RUNS, HOME_RUN, wait_path, evaluate

if __name__ == '__main__' and wait_path(RUNS/'exp32_refined'/'t3_stack_f1.json'):
    if evaluate([0,1], ['t2'], ['day_contrast'], 'exp32_state', 'discovery_day_contrast'):
        if evaluate([0,1], ['t1','t2','t3'], ['early_state'], 'exp32_state', 'discovery_early_state'):
            (HOME_RUN/'state_done').touch()
