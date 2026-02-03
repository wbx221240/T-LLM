export CUDA_VISIBLE_DEVICES=0,1
export HF_ENDPOINT=https://hf-mirror.com
###
 # @Author: wbx221240 221240001@smail.nju.edu.cn
 # @Date: 2025-10-27 23:21:51
 # @LastEditors: wbx221240 221240001@smail.nju.edu.cn
 # @LastEditTime: 2026-02-02 14:42:24
 # @FilePath: /CALF/scripts/long_term_forecasting/traffic.sh
 # @Description: 这是默认设置,请设置`customMade`, 打开koroFileHeader查看配置 进行设置: https://github.com/OBKoro1/koro1FileHeader/wiki/%E9%85%8D%E7%BD%AE
### 

seq_len=96
model=T-LLM
exp_name=T-LLM
task_name=long_term_forecast

for random_seed in 2021 
do

    for pred_len in 720 336 192 96
    do

    python run.py \
        --root_path ./datasets/traffic/ \
        --data_path traffic.csv \
        --is_training 1 \
        --task_name $task_name \
        --exp_name $exp_name \
        --model_id traffic_$model'_'$seq_len'_'$pred_len \
        --data custom \
        --seq_len $seq_len \
        --label_len 0 \
        --pred_len $pred_len \
        --batch_size 8 \
        --learning_rate 0.005 \
        --train_epochs 10 \
        --d_model 768 \
        --n_heads 4 \
        --d_ff 768 \
        --enc_in 862 \
        --dec_in 862 \
        --c_out 862 \
        --temporal_layers 2 \
        --gpt_layers 6 \
        --itr 1 \
        --model $model \
        --cos 1 \
        --tmax 10 \
        --r 8 \
        --lora_alpha 32 \
        --lora_dropout 0.1 \
        --patience 5 \
        --task_loss smooth_l1 \
        --feature_loss smooth_l1 \
        --output_loss smooth_l1 \
        --gpu 0 \
        --random_seed $random_seed

    echo '====================================================================================================================='
    done
done 
