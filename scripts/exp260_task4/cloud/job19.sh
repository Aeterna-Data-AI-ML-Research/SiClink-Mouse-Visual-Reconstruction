# EXP260: drawing networks with the unusual shapes at low weight (p1), fair test (w1) and final (f1); goes into the queue when job17.sh has made the predictions
while pgrep -f '[b]ash job17.sh' > /dev/null; do sleep 2; done
ls /tmp/siclink260/e_mice2_6_UX.npz /tmp/siclink260/e_mice2_6_FX.npz || exit 1
P=1,1,1,.5,.05,.1,.1,.1,0,0
cat > /tmp/new.txt <<R
dr mice1 w1 enc=_UX images=poolx kinds=$P oof=oofu rep=5 steps=4000 real=.3
dr mice2 w1 enc=_UX images=poolx kinds=$P oof=oofu rep=5 steps=4000 real=.3
mb mice1 _UX poolx $P w1 temp=2,3 steps=120 n=16 oof=oofu
mb mice2 _UX poolx $P w1 temp=1,1.5 steps=120 n=16 oof=oofu
dr mice1 f1 enc=_FX images=poolx kinds=$P oof=ooff rep=20 steps=6000 real=.3
dr mice2 f1 enc=_FX images=poolx kinds=$P oof=ooff rep=20 steps=6000 real=.3
R
(flock 9; cat /tmp/new.txt >> /tmp/q.txt) 9> /tmp/q.lock; echo queued
