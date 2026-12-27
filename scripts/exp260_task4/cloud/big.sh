# usage: big.sh out_dir      copies the large files of the final version from the rented machine to /tmp/siclink260 (they are not in its out folder)
A=$(cat $1/address)
for f in e_mice2_6_FX.npz e_mice1_6_FX.npz poolx.npz; do
  for try in 1 2 3; do
    $A "cat /tmp/siclink260/$f" > /tmp/siclink260/$f.part && $A "sha256sum < /tmp/siclink260/$f" > /tmp/siclink260/$f.sum && shasum -a 256 < /tmp/siclink260/$f.part > /tmp/siclink260/$f.sum2
    if [ "$(cut -c1-64 /tmp/siclink260/$f.sum)" = "$(cut -c1-64 /tmp/siclink260/$f.sum2)" ]; then mv /tmp/siclink260/$f.part /tmp/siclink260/$f; echo "$f copied and identical"; date; break; fi
    echo "$f: try $try failed"
  done
done
