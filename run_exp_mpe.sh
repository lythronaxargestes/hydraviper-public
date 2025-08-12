#/bin/bash
indices=($(seq 1 10))
for i in "${indices[@]}"
do
    seed=$RANDOM
    export CUDA_VISIBLE_DEVICES=$((($i - 1) % 4))
    echo $i "/1 on" $CUDA_VISIBLE_DEVICES

	nohup xvfb-run -a -s "-screen 0 1400x900x24" python -u main.py iviper maddpg mpe_simple_adversary -n IVIPER -ets 25 -ees 25 -dr -di 100 -rt 50 -re 50 -rx 50 -yc -yp -s $seed >adversary_iviper_$i.out 2>&1 &
	nohup xvfb-run -a -s "-screen 0 1400x900x24" python -u main.py iviper maddpg mpe_simple_spread -n IVIPER -ets 25 -ees 25 -dr -di 100 -rt 50 -re 50 -rx 50 -yc -yp -s $seed >spread_iviper_$i.out 2>&1 &

	nohup xvfb-run -a -s "-screen 0 1400x900x24" python -u main.py iviper maddpg mpe_simple_adversary -n IVIPER-550-5000 -ets 25 -ees 25 -dr -di 100 -rt 5 -re 50 -rx 50 -ma 50 -sm indep -yc -yp -s $seed >adversary_iviper_550_5000_$i.out 2>&1 &
	nohup xvfb-run -a -s "-screen 0 1400x900x24" python -u main.py iviper maddpg mpe_simple_spread -n IVIPER-550-5000 -ets 25 -ees 25 -dr -di 100 -rt 5 -re 50 -rx 50 -ma 50 -sm indep -yc -yp -s $seed >spread_iviper_550_5000_$i.out 2>&1 &

	nohup xvfb-run -a -s "-screen 0 1400x900x24" python -u main.py maviper maddpg mpe_simple_adversary -n MAVIPER -ets 25 -ees 25 -dr -di 100 -rt 50 -re 50 -rx 50 -sm joint -yc -yp -s $seed >adversary_maviper_$i.out 2>&1 &
	nohup xvfb-run -a -s "-screen 0 1400x900x24" python -u main.py maviper maddpg mpe_simple_spread -n MAVIPER -ets 25 -ees 25 -dr -di 100 -rt 50 -re 50 -rx 50 -sm joint -yc -yp -s $seed >spread_maviper_$i.out 2>&1 &

	nohup xvfb-run -a -s "-screen 0 1400x900x24" python -u main.py maviper maddpg mpe_simple_adversary -n MAVIPER-550-5000 -ets 25 -ees 25 -dr -di 100 -rt 5 -re 50 -rx 50 -ma 50 -sm joint -yc -yp -s $seed >adversary_maviper_550_5000_$i.out 2>&1 &
	nohup xvfb-run -a -s "-screen 0 1400x900x24" python -u main.py maviper maddpg mpe_simple_spread -n MAVIPER-550-5000 -ets 25 -ees 25 -dr -di 100 -rt 5 -re 50 -rx 50 -ma 50 -sm joint -yc -yp -s $seed >spread_maviper_550_5000_$i.out 2>&1 &

    export CUDA_VISIBLE_DEVICES=$((($CUDA_VISIBLE_DEVICES + 2) % 4))
    echo $i "/2 on" $CUDA_VISIBLE_DEVICES

	nohup xvfb-run -a -s "-screen 0 1400x900x24" python -u main.py hydraviper maddpg mpe_simple_adversary -n HYDRAVIPER -ets 25 -ees 25 -dr -di 100 -rt 50 -re 50 -rx 50 -sm joint -yc -yp -s $seed >adversary_hydraviper_$i.out 2>&1 &
	nohup xvfb-run -a -s "-screen 0 1400x900x24" python -u main.py hydraviper maddpg mpe_simple_spread -n HYDRAVIPER -ets 25 -ees 25 -dr -di 100 -rt 50 -re 50 -rx 50 -sm joint -yc -yp -s $seed >spread_hydraviper_$i.out 2>&1 &

	nohup xvfb-run -a -s "-screen 0 1400x900x24" python -u main.py hydraviper maddpg mpe_simple_adversary -n HYDRAVIPER-550-5000 -ets 25 -ees 25 -dr -di 100 -rt 50 -re 50 -rx 50 -ma 50 -sm ucb -sub 5000 -is -isi 100 -isb -1 -isa 500 -yc -yp -s $seed >adversary_hydraviper_550_5000_$i.out 2>&1 &
	nohup xvfb-run -a -s "-screen 0 1400x900x24" python -u main.py hydraviper maddpg mpe_simple_spread -n HYDRAVIPER-550-5000 -ets 25 -ees 25 -dr -di 100 -rt 50 -re 50 -rx 50 -ma 50 -sm ucb -sub 5000 -is -isi 100 -isb -1 -isa 500 -yc -yp -s $seed >spread_hydraviper_550_5000_$i.out 2>&1 &

	nohup xvfb-run -a -s "-screen 0 1400x900x24" python -u main.py iviper maddpg mpe_simple_adversary -n imitation -ets 25 -ees 25 -dr -di 100 -rt 50 -re 50 -rx 50 -tm imitation -yc -yp -s $seed >adversary_imitation_dt_$i.out 2>&1 &
	nohup xvfb-run -a -s "-screen 0 1400x900x24" python -u main.py iviper maddpg mpe_simple_spread -n imitation -ets 25 -ees 25 -dr -di 100 -rt 50 -re 50 -rx 50 -tm imitation -yc -yp -s $seed >spread_imitation_dt_$i.out 2>&1 &
done
