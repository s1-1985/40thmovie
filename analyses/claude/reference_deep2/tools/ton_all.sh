W=$1; cd /tmp; for s in A D E B C; do python3 $W/code/ton.py $W $s & done; wait; python3 - $W <<'P'
import json,sys; W=sys.argv[1]; d={}
for s in "ADEBC": d.update(json.load(open(f"{W}/ton_{s}.json")))
json.dump(d,open(W+"/ton.json","w")); print(d)
P
