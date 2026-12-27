# EXP262: predicted responses to other families of images (fampool.py); the models have not seen the check characters of part 0. No test recordings here.
cd /workspace/siclink/scripts/exp260_task4 || exit 1; export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python -u predict.py fampool _fam u1,u2,u3,u4 0 whole 2>&1 | tail -n 8; python -u predict.py pool _famb u1,u2,u3,u4 0 whole 2>&1 | tail -n 3
cp /tmp/siclink260/e_mice?_6_fam.npz /tmp/siclink260/e_mice?_6_famb.npz /workspace/siclink/out/; echo finished
