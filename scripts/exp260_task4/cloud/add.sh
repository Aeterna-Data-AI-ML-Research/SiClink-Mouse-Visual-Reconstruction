# usage: add.sh out_dir < lines      puts lines at the front of the queue of jobq.sh
A=$(cat $1/address); $A 'cat > /tmp/new.txt; (flock 9; cat /tmp/q.txt >> /tmp/new.txt; cp /tmp/new.txt /tmp/q.txt; wc -l < /tmp/q.txt) 9> /tmp/q.lock'
