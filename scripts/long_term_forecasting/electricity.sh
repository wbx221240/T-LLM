export CUDA_VISIBLE_DEVICES=0,1
###
 # @Author: wbx221240 221240001@smail.nju.edu.cn
 # @Date: 2025-10-27 23:21:51
 # @LastEditors: wbx221240 221240001@smail.nju.edu.cn
 # @LastEditTime: 2026-02-02 14:40:02
 # @FilePath: /CALF/scripts/long_term_forecasting/electricity.sh
 # @Description: 这是默认设置,请设置`customMade`, 打开koroFileHeader查看配置 进行设置: https://github.com/OBKoro1/koro1FileHeader/wiki/%E9%85%8D%E7%BD%AE
### 

seq_len=96
model=T-LLM
exp_name=T-LLM
task_name=long_term_forecast

for random_seed in 2021
do

    for pred_len in 336 720 96 192
    do

    python run.py \
        --root_path ./datasets/electricity/ \
        --data_path electricity.csv \
        --is_training 1 \
        --task_name $task_name \
        --exp_name $exp_name \
        --model_id ECL_$model'_'$seq_len'_'$pred_len \
        --data custom \
        --seq_len $seq_len \
        --label_len 0 \
        --pred_len $pred_len \
        --batch_size 16 \
        --learning_rate 0.0005 \
        --train_epochs 20 \
        --d_model 768 \
        --n_heads 4 \
        --d_ff 768 \
        --dropout 0.3 \
        --enc_in 321 \
        --c_out 321 \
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
        --gpu 1 \
        --random_seed $random_seed \

    echo '====================================================================================================================='
    done
done
