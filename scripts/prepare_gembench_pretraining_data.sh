#!/bin/bash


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

# Simple for loop to process each task
for task in "${TASKS[@]}"; do
  IFS='+' read -ra parts <<< "$task"
  task_name="${parts[0]}"
  variation="${parts[1]}"
  echo "Process task:  $task_name$variation"
  python keypoint_predictor/prepare_keypoint_data.py --task_name ${task_name} --task_variation ${variation} --sampling_method 4 --cot 9
  python keypoint_predictor/prepare_keypoint_data.py --task_name ${task_name} --task_variation ${variation} --sampling_method 2 --cot 9 --aug_num 3 --prepare_val
done


# prepare object position dataset
python keypoint_predictor/prepare_keypoint_data.py --task_name gembench --prepare_object_keypoints
python keypoint_predictor/prepare_keypoint_data.py --task_name gembench --prepare_object_keypoints --prepare_val