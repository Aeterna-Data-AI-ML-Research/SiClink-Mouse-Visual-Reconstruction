"""EXP252: unpack the published v10 Task 3 images and compare them with EXP243. Usage: v10_t3.py RELEASE_DIR OUT_DIR"""
import sys,csv,io,zipfile,numpy as np
from pathlib import Path
from PIL import Image
V,O=map(Path,sys.argv[1:3])
pic=np.load('data/official_dataset/train/pictures.npz')['images']
z=np.load(V/'own_pixels.npz',allow_pickle=False);own=dict(zip(z['sample_ids'].tolist(),range(len(z['sample_ids']))));im=z['images']
v10={};form={}
for r in csv.DictReader(open(V/'predictions_index.csv')):
    s=r['sample_id']
    if not s.startswith('test_task3'):continue
    form[r['kind'],r['form']]=form.get((r['kind'],r['form']),0)+1
    if s in own:v10[s]=im[own[s]]
    else:
        p=pic[int(r['char_idx'])];v10[s]=np.uint8(p>=128)*255 if 'bin' in r['form'].lower() else p
print('task 3 row kinds',form)
a=np.stack([v10[f'test_task3_pic{i}'] for i in range(21984)])
with zipfile.ZipFile('submissions/exp243_t3_exact_gray/submission.zip') as q:
    b=np.stack([np.asarray(Image.open(io.BytesIO(q.read(f'task3/test_task3_pic{i}.png')))) for i in range(21984)])
np.savez(O/'t3_test_images.npz',v10=a,exp243=b)
k=np.packbits(pic.reshape(2748,-1)>=128,axis=1);look={x.tobytes():i for i,x in enumerate(k)}
g=lambda x:np.array([look.get(np.packbits(y>=128).tobytes(),-1) for y in x])
ga,gb=g(a),g(b)
print('v10: training glyph',(ga>=0).mean().round(3),'| exp243: training glyph',(gb>=0).mean().round(3),'| same glyph',((ga==gb)&(ga>=0)).mean().round(3))
f=lambda x:(x.reshape(len(x),-1)/255.)
A,B=f(a.astype('f4')),f(b.astype('f4'));A-=A.mean(1,keepdims=True);B-=B.mean(1,keepdims=True)
c=(A*B).sum(1)/np.sqrt((A**2).sum(1)*(B**2).sum(1));print('pixel correlation between them, mean',c.mean().round(3))
