#!/bin/bash

cd VLM-finetune

export COPPELIASIM_ROOT=/xxx/CoppeliaSim_Player_V4_1_0_Ubuntu20_04 # update this dir
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$COPPELIASIM_ROOT
export QT_QPA_PLATFORM_PLUGIN_PATH=$COPPELIASIM_ROOT
Xvfb :0 -screen 0 1024x768x24 +extension GLX +render -noreset & export DISPLAY=:0

TASKS=(
    "basketball_in_hoop"
    "close_box"
    "close_laptop_lid"
    "empty_dishwasher"
    "get_ice_from_fridge"
    "hockey"
    "meat_on_grill"
    "move_hanger"
    "wipe_desk"
    "open_drawer"
    "slide_block_to_target"
    "reach_and_drag"
    "put_money_in_safe"
    "place_wine_at_rack_location"
    "insert_onto_square_peg"
    "stack_cups"
    "turn_oven_on"
    "straighten_rope"
    "setup_chess"
    "scoop_with_spatula"
)

# Simple for loop to process each task
for task in "${TASKS[@]}"; do
    python keypoint_predictor/prepare_keypoint_data.py --task_name $task --sampling_method 4 --cot 6
    python keypoint_predictor/prepare_keypoint_data.py --task_name $task --sampling_method 2 --cot 6 --aug_num 3 --prepare_val
done