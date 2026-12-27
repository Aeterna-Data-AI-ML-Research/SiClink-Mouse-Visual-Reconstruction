#!/bin/bash
# EXP264: folder with everything the rescoring of the Task 3 networks needs (refill2.sh; real trials of both mice, rehearsal of mouse 1), as links; with an address also the upload.      usage: t3nets.sh folder [out_dir of keep.sh]
W=/Volumes/pics/kaggle/SiClink/wt-o3q3w6; Q=$W/runs/exp256_order_v2; D=$1; mkdir -p $D/runs/exp256_order_v2 $D/runs/exp259_overnight $D/scripts || exit 1
cd $Q || exit 1; L="joint_g3h.npz joint_g3r.npz joint_t1.npz"
for m in mice1 mice2; do s=""; f=f5w; n="cf0 crf c0 cr0"; [ $m = mice2 ] && { s=_q; f=f4x; n="cf0 crf cf2 crf2"; }
  L="$L $(echo ev_${m}_[1-5].npz) passes_t3_$m.npz groups_${m}_5$s.npz $(echo gaps_q3_${m}_[1-4].npz) $(echo gaps_${f}_${m}_[1-4].npz) t2_ad_$m.npz arnet6_Rk8f_$m.pt arnet6_Rk9f_$m.pt $(for t in $n; do echo arnet4_R${t}_$m.pt; done)"; done
L="$L arnet5_Rgf0_mice2.pt arnet5_Rgrf_mice2.pt passes_t2_mice1.npz passes_p2_mice1.npz groups_mice1_5.npz $(echo gaps_p2_mice1_[1-4].npz) $(echo gaps_b32w_mice1_[1-4].npz) arnet4_cf0_mice1.pt arnet4_crf_mice1.pt arnet4_c0_mice1.pt arnet4_cr0_mice1.pt arnet6_k8f_mice1.pt arnet6_k9f_mice1.pt"
for f in $L; do [ -s $f ] || { echo "MISSING $f"; bad=1; }; ln -sf $Q/$f $D/runs/exp256_order_v2/$f; done; [ -z "$bad" ] || exit 2
ln -sf $W/runs/exp259_overnight/crosspred.npz $D/runs/exp259_overnight/; echo "$(ls $D/runs/exp256_order_v2 | wc -l) files, $(du -shL $D/runs | cut -f1)"
[ -n "$2" ] || exit 0
A=$(cat "$2/address") || exit 1; S=${A% *}; R=${A##* }; F=/workspace/siclink/t3nets
$S $R "mkdir -p $F/runs/exp256_order_v2 $F/runs/exp259_overnight $F/scripts"
rsync -aL --exclude __pycache__ --exclude "._*" -e "$S" $W/scripts/exp256_order_v2 $W/scripts/exp252_neuroclip_t3 $R:$F/scripts/ &
rsync -aL -e "$S" $D/runs/exp259_overnight/ $R:$F/runs/exp259_overnight/ &
for p in "ev_mice1*" "ev_mice2*" "gaps_*" "[!eg]*" "groups*"; do ( cd $D/runs/exp256_order_v2 && rsync -aL -e "$S" $p $R:$F/runs/exp256_order_v2/ ) & done; wait
$S $R "sed -i \"s/dev = 'mps'/dev = 'cuda'/\" $F/scripts/exp256_order_v2/nce.py; grep -c \"dev = 'cuda'\" $F/scripts/exp256_order_v2/nce.py; ls $F/runs/exp256_order_v2 | wc -l"
