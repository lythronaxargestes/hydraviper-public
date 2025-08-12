#/bin/bash
indices=($(seq 1 10))
for i in "${indices[@]}"
do
    seed=$RANDOM
    export CUDA_VISIBLE_DEVICES=$((($i - 1) % 4))
    echo $i "/1 on" $CUDA_VISIBLE_DEVICES

	nohup xvfb-run -a -s "-screen 0 1400x900x24" python -u main.py iviper mplight tsc_cologne3 -n IVIPER -ets 125 -ees 125 -dr -di 100 -rt 10 -re 10 -rx 10 -ma 50 -yc -yp -s $seed >cologne3_iviper_$i.out 2>&1 &
	nohup xvfb-run -a -s "-screen 0 1400x900x24" python -u main.py iviper mplight tsc_ingolstadt7 -n IVIPER -ets 125 -ees 125 -dr -di 100 -rt 10 -re 10 -rx 10 -ma 50 -yc -yp -s $seed >ingolstadt7_iviper_$i.out 2>&1 &

	nohup xvfb-run -a -s "-screen 0 1400x900x24" python -u main.py iviper mplight tsc_cologne3 -n IVIPER-110-100 -ets 125 -ees 125 -dr -di 100 -rt 1 -re 10 -rx 10 -ma 50 -sm indep -yc -yp -s $seed >cologne3_iviper_110_100_$i.out 2>&1 &
	nohup xvfb-run -a -s "-screen 0 1400x900x24" python -u main.py iviper mplight tsc_ingolstadt7 -n IVIPER-110-100 -ets 125 -ees 125 -dr -di 100 -rt 1 -re 10 -rx 10 -ma 50 -sm indep -yc -yp -s $seed >ingolstadt7_iviper_110_100_$i.out 2>&1 &

	nohup xvfb-run -a -s "-screen 0 1400x900x24" python -u main.py maviper mplight tsc_cologne3 -n MAVIPER -ets 125 -ees 125 -dr -di 100 -rt 10 -re 10 -rx 10 -ma 50 -sm joint -yc -yp -s $seed >cologne3_maviper_$i.out 2>&1 &
	nohup xvfb-run -a -s "-screen 0 1400x900x24" python -u main.py maviper mplight tsc_ingolstadt7 -n MAVIPER -ets 125 -ees 125 -dr -di 100 -rt 10 -re 10 -rx 10 -ma 50 -sm joint -yc -yp -s $seed >ingolstadt7_maviper_$i.out 2>&1 &

	nohup xvfb-run -a -s "-screen 0 1400x900x24" python -u main.py maviper mplight tsc_cologne3 -n MAVIPER-110-100 -ets 125 -ees 125 -dr -di 100 -rt 1 -re 10 -rx 10 -ma 50 -sm joint -yc -yp -s $seed >cologne3_maviper_110_100_$i.out 2>&1 &
	nohup xvfb-run -a -s "-screen 0 1400x900x24" python -u main.py maviper mplight tsc_ingolstadt7 -n MAVIPER-110-100 -ets 125 -ees 125 -dr -di 100 -rt 1 -re 10 -rx 10 -ma 50 -sm joint -yc -yp -s $seed >ingolstadt7_maviper_110_100_$i.out 2>&1 &

    export CUDA_VISIBLE_DEVICES=$((($CUDA_VISIBLE_DEVICES + 2) % 4))
    echo $i "/2 on" $CUDA_VISIBLE_DEVICES

	nohup xvfb-run -a -s "-screen 0 1400x900x24" python -u main.py hydraviper mplight tsc_cologne3 -n HYDRAVIPER -ets 125 -ees 125 -dr -di 100 -rt 10 -re 10 -rx 10 -ma 50 -sm joint -yc -yp -s $seed >cologne3_hydraviper_$i.out 2>&1 &
	nohup xvfb-run -a -s "-screen 0 1400x900x24" python -u main.py hydraviper mplight tsc_ingolstadt7 -n HYDRAVIPER -ets 125 -ees 125 -dr -di 100 -rt 10 -re 10 -rx 10 -ma 50 -sm joint -yc -yp -s $seed >ingolstadt7_hydraviper_$i.out 2>&1 &

    nohup xvfb-run -a -s "-screen 0 1400x900x24" python -u main.py hydraviper mplight tsc_cologne3 -n HYDRAVIPER-110-100 -ets 125 -ees 125 -dr -di 100 -rt 10 -re 10 -rx 10 -ma 50 -sm ucb -sub 100 -is -isi 100 -isb -1 -isa 100 -yc -yp -s $seed >cologne3_hydraviper_110_100_$i.out 2>&1 &
    nohup xvfb-run -a -s "-screen 0 1400x900x24" python -u main.py hydraviper mplight tsc_ingolstadt7 -n HYDRAVIPER-110-100 -ets 125 -ees 125 -dr -di 100 -rt 10 -re 10 -rx 10 -ma 50 -sm ucb -sub 100 -is -isi 100 -isb -1 -isa 100 -yc -yp -s $seed >ingolstadt7_hydraviper_110_100_$i.out 2>&1 &

	nohup xvfb-run -a -s "-screen 0 1400x900x24" python -u main.py iviper mplight tsc_cologne3 -n imitation -ets 125 -ees 125 -dr -di 100 -rt 10 -re 10 -rx 10 -ma 50 -tm imitation -yc -yp -s $seed >cologne3_imitation_dt_$i.out 2>&1 &
	nohup xvfb-run -a -s "-screen 0 1400x900x24" python -u main.py iviper mplight tsc_ingolstadt7 -n imitation -ets 125 -ees 125 -dr -di 100 -rt 10 -re 10 -rx 10 -ma 50 -tm imitation -yc -yp -s $seed >ingolstadt7_imitation_dt_$i.out 2>&1 &
done
