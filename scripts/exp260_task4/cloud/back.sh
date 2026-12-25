# usage: back.sh out_dir      copies the results of the rented machine back now
A=$(cat $1/address); H=${A##* }; caffeinate -i rsync -a -e "${A% *}" $H:/workspace/siclink/out/ $1/ 2>&1 | tail -n 2; ls -la $1 | grep "e_mice\|core_f\|oof[uf]\|d_mice._6_f" | grep -v "\._" | cut -c25-110
