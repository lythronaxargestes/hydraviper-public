#/bin/bash
for i in $(seq 1 10)
do
    kernprof -o iviper_pd_prof_$i.out -l main.py iviper maddpg mpe_simple_adversary -n IVIPER -ets 25 -ees 25 -dr -di 100 -rt 50 -re 50 -rx 50 -ma 2000
    kernprof -o maviper_pd_prof_$i.out -l main.py maviper maddpg mpe_simple_adversary -n MAVIPER -ets 25 -ees 25 -dr -di 100 -rt 50 -re 50 -rx 50 -ma 2000 -sm joint
    kernprof -o hydraviper_pd_prof_$i.out -l main.py hydraviper maddpg mpe_simple_adversary -n HYDRAVIPER -ets 25 -ees 25 -dr -di 100 -rt 50 -re 50 -rx 50 -ma 2000 -sm ucb -sub 5000 -is -isi 100 -isb -1 -isa 5000
    kernprof -o hydraviper_pd_lb_prof_$i.out -l main.py hydraviper maddpg mpe_simple_adversary -n HYDRAVIPER_lb -ets 25 -ees 25 -dr -di 100 -rt 50 -re 50 -rx 50 -ma 2000 -sm ucb -sub 1500 -is -isi 100 -isb -1 -isa 500

    kernprof -o iviper_cn_prof_$i.out -l main.py iviper maddpg mpe_simple_spread -n IVIPER -ets 25 -ees 25 -dr -di 100 -rt 50 -re 50 -rx 50 -ma 2000
    kernprof -o maviper_cn_prof_$i.out -l main.py maviper maddpg mpe_simple_spread -n MAVIPER -ets 25 -ees 25 -dr -di 100 -rt 50 -re 50 -rx 50 -ma 2000 -sm joint
    kernprof -o hydraviper_cn_prof_$i.out -l main.py hydraviper maddpg mpe_simple_spread -n HYDRAVIPER -ets 25 -ees 25 -dr -di 100 -rt 50 -re 50 -rx 50 -ma 2000 -sm ucb -sub 5000 -is -isi 100 -isb -1 -isa 5000
    kernprof -o hydraviper_cn_lb_prof_$i.out -l main.py hydraviper maddpg mpe_simple_spread -n HYDRAVIPER_lb -ets 25 -ees 25 -dr -di 100 -rt 50 -re 50 -rx 50 -ma 2000 -sm ucb -sub 1500 -is -isi 100 -isb -1 -isa 500

    kernprof -o iviper_cc_prof_$i.out -l main.py iviper mplight tsc_cologne3 -n IVIPER -ets 125 -ees 125 -dr -di 100 -rt 10 -re 10 -rx 10 -ma 2000
    kernprof -o maviper_cc_prof_$i.out -l main.py maviper mplight tsc_cologne3 -n MAVIPER -ets 125 -ees 125 -dr -di 100 -rt 10 -re 10 -rx 10 -ma 2000 -sm joint
    kernprof -o hydraviper_cc_prof_$i.out -l main.py hydraviper mplight tsc_cologne3 -n HYDRAVIPER -ets 125 -ees 125 -dr -di 100 -rt 10 -re 10 -rx 10 -ma 2000 -sm ucb -sub 1000 -is -isi 100 -isb -1 -isa 1000
    kernprof -o hydraviper_cc_lb_prof_$i.out -l main.py hydraviper mplight tsc_cologne3 -n HYDRAVIPER_lb -ets 125 -ees 125 -dr -di 100 -rt 10 -re 10 -rx 10 -ma 2000 -sm ucb -sub 100 -is -isi 100 -isb -1 -isa 100

    kernprof -o iviper_ic_prof_$i.out -l main.py iviper mplight tsc_ingolstadt7 -n IVIPER -ets 125 -ees 125 -dr -di 100 -rt 10 -re 10 -rx 10 -ma 2000
    kernprof -o maviper_ic_prof_$i.out -l main.py maviper mplight tsc_ingolstadt7 -n MAVIPER -ets 125 -ees 125 -dr -di 100 -rt 10 -re 10 -rx 10 -ma 2000 -sm joint
    kernprof -o hydraviper_ic_prof_$i.out -l main.py hydraviper mplight tsc_ingolstadt7 -n HYDRAVIPER -ets 125 -ees 125 -dr -di 100 -rt 10 -re 10 -rx 10 -ma 2000 -sm ucb -sub 1000 -is -isi 100 -isb -1 -isa 1000
    kernprof -o hydraviper_ic_lb_prof_$i.out -l main.py hydraviper mplight tsc_ingolstadt7 -n HYDRAVIPER_lb -ets 125 -ees 125 -dr -di 100 -rt 10 -re 10 -rx 10 -ma 2000 -sm ucb -sub 100 -is -isi 100 -isb -1 -isa 100
    kernprof -o hydraviper_ic_r_prof_$i.out -l main.py hydraviper mplight tsc_ingolstadt7 -n HYDRAVIPER -ets 125 -ees 125 -dr -di 100 -rt 10 -re 10 -rx 10 -ma 2000 -sm ucb -sub 1000 -is -isi 100 -isb -1 -isa 1000 -gm random -gcn 2
    kernprof -o hydraviper_ic_c_prof_$i.out -l main.py hydraviper mplight tsc_ingolstadt7 -n HYDRAVIPER -ets 125 -ees 125 -dr -di 100 -rt 10 -re 10 -rx 10 -ma 2000 -sm ucb -sub 1000 -is -isi 100 -isb -1 -isa 1000 -gm str -gs [[0,1,2],[3,4,5,6]]
    kernprof -o hydraviper_ic_gp_prof_$i.out -l main.py hydraviper mplight tsc_ingolstadt7 -n HYDRAVIPER -ets 125 -ees 125 -dr -di 100 -rt 10 -re 10 -rx 10 -ma 2000 -sm ucb -sub 1000 -is -isi 100 -isb -1 -isa 1000 -gm partition -gcn 2
    kernprof -o hydraviper_ic_mk_prof_$i.out -l main.py hydraviper mplight tsc_ingolstadt7 -n HYDRAVIPER -ets 125 -ees 125 -dr -di 100 -rt 10 -re 10 -rx 10 -ma 2000 -sm ucb -sub 1000 -is -isi 100 -isb -1 -isa 1000 -gm marginal -gca kmeans -gcn 2
    kernprof -o hydraviper_ic_mp_prof_$i.out -l main.py hydraviper mplight tsc_ingolstadt7 -n HYDRAVIPER -ets 125 -ees 125 -dr -di 100 -rt 10 -re 10 -rx 10 -ma 2000 -sm ucb -sub 1000 -is -isi 100 -isb -1 -isa 1000 -gm marginal -gca partition -gcn 2
done
