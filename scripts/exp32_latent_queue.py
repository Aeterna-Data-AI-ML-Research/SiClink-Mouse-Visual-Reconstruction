from scripts.supervise_exp32 import HOME_RUN,wait_path,launch,evaluate

if __name__=='__main__' and wait_path(HOME_RUN/'gpu_discovery_done'):
    for f in [0,1]:
        if not launch(['scripts/train_exp32_latent.py','--fold',str(f)],HOME_RUN/f'latent_fit_f{f}.log'):
            raise SystemExit(1)
    evaluate([0,1],['t1','t2','t3'],['latent_gauss'],'exp32_refined','discovery_latent')
