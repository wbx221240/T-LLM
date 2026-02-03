export CUDA_VISIBLE_DEVICES=0,1
export PROMPT_TOKEN=True

seq_len=96
model=T-LLM
task_name=long_term_forecast
exp_name=T-LLM
for random_seed in 2021
do 

    for pred_len in 96 192 336 720;do
        python run.py \
            --root_path ./datasets/ETT-small/ \
            --exp_name $exp_name \
            --data_path ETTh1.csv \
            --is_training 1 \
            --task_name $task_name \
            --model_id $dataset'_'$model'_'$seq_len'_'$pred_len \
            --data $dataset \
            --seq_len $seq_len \
            --label_len 0 \
            --pred_len $pred_len \
            --batch_size 256 \
            --learning_rate 0.0005 \
            --lradj type1 \
            --train_epochs 20 \
            --d_model 768 \
            --n_heads 4 \
            --d_ff 768 \
            --dropout 0.3 \
            --enc_in 7 \
            --c_out 7 \
            --temporal_layers 2 \
            --gpt_layers 6 \
            --itr 1 \
            --model $model \
            --r 8 \
            --lora_alpha 32 \
            --lora_dropout 0.1 \
            --patience 5 \
            --gpu 1 \
            --random_seed $random_seed

        echo '====================================================================================================================='
    done
done
