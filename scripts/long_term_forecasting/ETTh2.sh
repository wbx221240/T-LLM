export CUDA_VISIBLE_DEVICES=0,1

seq_len=96
model=T-LLM
task_name=long_term_forecast
exp_name=T-LLM
dataset=ETTh2
for random_seed in 2021
do
    for pred_len in 720 96 192 336
    do

    python run.py \
        --root_path ./datasets/ETT-small/ \
        --data_path $dataset.csv \
        --is_training 1 \
        --task_name $task_name \
        --exp_name $exp_name \
        --model_id ETTh2_$model'_'$seq_len'_'$pred_len \
        --data ETTh2 \
        --seq_len $seq_len \
        --label_len 0 \
        --pred_len $pred_len \
        --batch_size 256 \
        --learning_rate 0.0001 \
        --lradj type1 \
        --train_epochs 100 \
        --d_model 768 \
        --n_heads 4 \
        --d_ff 768 \
        --dropout 0.3 \
        --enc_in 7 \
        --c_out 7 \
        --temporal_layers 6 \
        --gpt_layers 6 \
        --itr 1 \
        --model $model \
        --tmax 20 \
        --cos 1 \
        --r 8 \
        --lora_alpha 32 \
        --lora_dropout 0.1 \
        --patience 5 \
        --gpu 0 \
        --random_seed $random_seed 


    echo '====================================================================================================================='
    done
done
