# EXP264: Task 3 with the state of the brain around a place and the after-effect of the character before. Needs the decodes of assign5.py cut=hmm (rehearsal b31h / b21h, real f5h / f4h) and the scores argap_*.npz of the networks.
# usage: state_clues.sh reh | real | score  [1 | 2: only this mouse]        reh: rehearsal with hidden labels -> b32w (mouse 1), b23w (mouse 2); real: the test trials -> f5w, f4x; score: official OCF of the rehearsal
cd "$(dirname "$0")" || exit 1; P=${PY:-python}; export OMP_NUM_THREADS=${OMP_NUM_THREADS:-3}
[ $1 = score ] || $P make_assign6.py || exit 1; w=${2:-12}
case $1 in reh) g="gaps=p2 passes=t2"; f1=b31h; f2=b21h;; real) g="gaps=q3 passes=t3"; f1=f5h; f2=f4h;; score) $P imgs2.py b32w,b23w yn1h c1x; exit;; *) sed -n 2,3p "$0"; exit 1;; esac
R=""; [ $1 = real ] && R="gaps=q3 rfree=t3"
case $w in *1*)
  $P clues8.py mice1 $g tag=c fill=$f1 && $P clues9.py mice1 $g fill=$f1 && $P clues9.py mice1 $g fill=$f1 nb=3 tag=t || exit 2
  A="cf0P,crfP,c0P,cr0P,k8f,k9f reh=p2 free=t2 cut=hmm ridge=.03 add=8c:0,1,2+9t:0,1+9:0,1"
  if [ $1 = reh ]; then $P assign6.py mice1 $A save=b32w || exit 3; else $P assign6.py mice1 $A $R real=Rcf0P,RcrfP,Rc0P,Rcr0P,Rk8f,Rk9f save=f5w || exit 3; fi;; esac
case $w in *2*)
  $P clues8.py mice2 $g tag=c fill=$f2 && $P clues8.py mice2 $g tag=d nbin=4 fill=$f2 && $P clues8.py mice2 $g tag=h nbin=3 taus=3,10,40,150,600 fill=$f2 && $P afterk.py mice2 $g && $P afterk2.py mice2 $g || exit 2
  A="cf0P,crfP,cf2P,crf2P,gf0,grf,k8f,k9f reh=p2 free=t2 cut=hmm quick=1 add=8c:0,1,2+8d:1,2+8h:1,2+F:1+G:1,2"
  if [ $1 = reh ]; then $P assign6.py mice2 $A save=b23w || exit 3; else $P assign6.py mice2 $A $R real=Rcf0P,RcrfP,Rcf2P,Rcrf2P,Rgf0,Rgrf,Rk8f,Rk9f save=f4x || exit 3; fi;; esac
echo "finished $1 $w"
