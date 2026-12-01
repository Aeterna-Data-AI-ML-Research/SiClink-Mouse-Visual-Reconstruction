from scripts.supervise_exp32 import RUNS,launch

if __name__=='__main__':
    out=RUNS/'exp43_fullbank'
    out.mkdir(exist_ok=True)
    for i in (3,2,0,1):
        if not launch(['scripts/exp40_transfer.py','--task','t3','--position',str(i),'--temperature','.36','--factor'],out/f't3_{i}.log'):
            break
    else:
        (out/'finished').touch()
