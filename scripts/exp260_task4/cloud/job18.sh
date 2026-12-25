# EXP260: does a kernel model on hand-made features add something to the networks? (starts when the card has 7 GB free)
cd /workspace/siclink/scripts/exp260_task4 || exit 1; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
room() { while [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)" -lt 7000 ]; do sleep 4; done; }
room; python gp.py enc=_U
room; python gp.py enc=_r3 part=3
echo finished
