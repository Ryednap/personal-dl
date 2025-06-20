# for current sota
python main.py  --base-lr 0.001 --max-iters 35000 --optimizer adamw --weight-decay 0.0004 --eval-iters 100 sota --warmup-iters 2000 --constant-iters 8000 --exp-gamma 0.9998

# for cyclic
python main.py  --base-lr 0.001 --max-lr 0.006 --max-iters 25000 --optimizer nesterov --weight-decay 0.0004 --eval-iters 100 cyclic --step-size 2000 --mode exp_range --phase-num-cycles 4,3,3

# for fixed
python main.py --base-lr 0.001 --max-iters 25000 --optimizer adamw --weight-decay 0.0004 --eval-iters 100 fixed