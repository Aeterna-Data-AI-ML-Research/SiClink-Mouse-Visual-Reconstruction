# EXP259: the best rehearsed recipes applied to the real Task 3 data, one network at a time, after clean2.sh. Mouse 2 = b13 (four networks), mouse 1 = b13 (four networks, equal weights). Nothing is submitted.
cd /Volumes/pics/kaggle/SiClink/wt-o3q3w6/scripts/exp256_order_v2 || exit 1
P=/Users/mz/.venvs/siclink/bin/python; L=../../runs/exp256_order_v2
while pgrep -f '[a]rnet4.py mice2' > /dev/null; do sleep 5; done
for x in Rcf0 Rcrf Rcf2 Rcrf2; do [ -f $L/argap_${x}_mice2.npz ] || { echo "missing $x"; exit 1; }; done
bash refill.sh mice2 q3 q3 r8 P "Rcf0 Rcrf Rcf2 Rcrf2" real
$P -B assign4.py mice2 cf0P,crfP,cf2P,crf2P reh=p2 free=t2 real=Rcf0P,RcrfP,Rcf2P,Rcrf2P gaps=q3 rfree=t3 save=f2 2>&1 | tail -n 12 | cut -c1-220
bash refill.sh mice1 q3 q3 r9 P "Rcf0 Rcrf Rc0 Rcr0" real
$P -B assign4.py mice1 cf0P,crfP,c0P,cr0P reh=p2 free=t2 plain=1 real=Rcf0P,RcrfP,Rc0P,Rcr0P gaps=q3 rfree=t3 save=f1 2>&1 | tail -n 12 | cut -c1-220
echo "[$(date +%H:%M)] real data of both mice decoded"
