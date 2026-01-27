#!/bin/bash

NODE=5880i0
TAG=sft_episodes_20_lang_keypoints_cot_9_epochs_1_lr_3e4
DATA_TYPE=lang_keypoints
COT=9
EPOCHS=1
LR=0.0003
EVAL_SAVE_STEPS=250
INCLUDE_LANG_PLAN=gembench

cd /bd_byt${NODE}/users/jhu/VLM-finetune-gembench
source /bd_byt${NODE}/users/jhu/miniconda3/bin/activate
conda activate robot-vlm

setup_${NODE}_hf

export NCCL_P2P_DISABLE="1"
export NCCL_IB_DISABLE="1"

# Define base directory
BASE_DIR="/bd_byt${NODE}/users/jhu/VLM-finetune-gembench/data/gembench"

# Define all task variations
TASKS=(
    "push_button+0"
    "push_button+3"
    "push_button+4"
    "close_fridge+0"
    "close_laptop_lid+0"
    "close_microwave+0"
    "open_door+0"
    "open_box+0"
    "open_drawer+0"
    "open_drawer+2"
    "pick_and_lift+0"
    "pick_and_lift+2"
    "pick_and_lift+7"
    "pick_up_cup+8"
    "pick_up_cup+9"
    "pick_up_cup+11"
    "stack_blocks+30"
    "stack_blocks+36"
    "stack_blocks+39"
    "put_groceries_in_cupboard+0"
    "put_groceries_in_cupboard+3"
    "put_money_in_safe+0"
    "put_money_in_safe+1"
    "slide_block_to_color_target+0"
    "slide_block_to_color_target+1"
    "reach_and_drag+14"
    "reach_and_drag+18"
    "close_jar+15"
    "close_jar+16"
    "light_bulb_in+17"
    "light_bulb_in+19"
)

# Build dataset paths array
DATASET_TRAIN_PATHS=()
DATASET_VAL_PATHS=()
for task in "${TASKS[@]}"; do
    IFS='+' read -ra parts <<< "$task"
    task_name="${parts[0]}"
    variation="${parts[1]}"

    train_path="$BASE_DIR/train/$task_name/variation${variation}_${DATA_TYPE}_20_episodes_cot_${COT}_sampling_4_wo_lang_aug/keypoints.jsonl"
    val_path="$BASE_DIR/val/$task_name/variation${variation}_val_${DATA_TYPE}_cot_${COT}_sampling_2_aug_3_wo_lang_aug/keypoints.jsonl"

    DATASET_TRAIN_PATHS+=("$train_path")
    DATASET_VAL_PATHS+=("$val_path")
done


DATASET_TRAIN_PATHS+=("/bd_byt${NODE}/users/jhu/VLM-finetune-gembench/utils/language_plan/${INCLUDE_LANG_PLAN}_lang_plan.jsonl")
DATASET_VAL_PATHS+=("/bd_byt${NODE}/users/jhu/VLM-finetune-gembench/utils/language_plan/val_${INCLUDE_LANG_PLAN}_lang_plan.jsonl")

DATASET_TRAIN_PATHS+=("$BASE_DIR/object_keypoints/${INCLUDE_LANG_PLAN}_object_keypoints.jsonl")
DATASET_VAL_PATHS+=("$BASE_DIR/object_keypoints_val/${INCLUDE_LANG_PLAN}_object_keypoints.jsonl")


python train.py --tag $TAG --task_name "${TASKS[@]}" --num_episodes 50 --data_type $DATA_TYPE --cot $COT --epochs $EPOCHS --lr $LR --eval_save_steps $EVAL_SAVE_STEPS --only_save_args --include_lang_plan ${INCLUDE_LANG_PLAN}

CUDA_VISIBLE_DEVICES=0,1,2,3 \
NPROC_PER_NODE=4 \
MASTER_PORT=29501 \
swift sft \
    --model Qwen/Qwen2.5-VL-3B-Instruct \
    --train_type lora \
    --dataset "${DATASET_TRAIN_PATHS[@]}" \
    --val_dataset "${DATASET_VAL_PATHS[@]}" \
    --torch_dtype bfloat16 \
    --num_train_epochs $EPOCHS \
    --per_device_train_batch_size 2 \
    --per_device_eval_batch_size 4 \
    --learning_rate $LR \
    --lora_rank 8 \
    --lora_alpha 32 \
    --freeze_llm False \
    --freeze_vit False \
    --freeze_aligner True \
    --target_modules all-linear \
    --gradient_accumulation_steps 8 \
    --eval_steps $EVAL_SAVE_STEPS \
    --save_steps $EVAL_SAVE_STEPS \
    --save_total_limit 10 \
    --logging_steps 10 \
    --output_dir output/$TAG \
    --warmup_ratio 0.05 \
    --dataloader_num_workers 4 \
    --gradient_checkpointing_kwargs '{"use_reentrant": false}'
