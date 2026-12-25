import numpy as np
D = '/Volumes/pics/kaggle/SiClink/Untitled/data/official_dataset/'
for p in ('test/task2/mice1/session5.npz', 'test/task3/mice1/session1.npz', 'test/task1/mice1/session1.npz', 'train/mice1/session1.npz'):
    z = np.load(D + p, allow_pickle=True)
    print(p)
    for k in z.files:
        try:
            a = z[k]; print('   ', k, a.shape, a.dtype, (a.reshape(-1)[:3].tolist() if a.size and a.dtype != object else ''))
        except Exception as e: print('   ', k, e)
