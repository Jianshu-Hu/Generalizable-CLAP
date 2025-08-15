#!/bin/bash

cd VLM-finetune

export COPPELIASIM_ROOT=/xx/CoppeliaSim_Player_V4_1_0_Ubuntu20_04 # update this dir
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$COPPELIASIM_ROOT
export QT_QPA_PLATFORM_PLUGIN_PATH=$COPPELIASIM_ROOT
Xvfb :0 -screen 0 1024x768x24 +extension GLX +render -noreset & export DISPLAY=:0

seed=0
data_dir=data/gembench
img_size=256

# L1 for training and validation; L1, L2, L3, L4 for testing

L1_tasks=("push_button" "push_button" "push_button" "close_fridge" "close_laptop_lid" "close_microwave" "open_door" "open_box" "open_drawer" "open_drawer" "pick_and_lift" "pick_and_lift"
"pick_and_lift" "pick_up_cup" "pick_up_cup" "pick_up_cup" "stack_blocks" "stack_blocks" "stack_blocks" "put_groceries_in_cupboard" "put_groceries_in_cupboard" "put_money_in_safe"
"put_money_in_safe" "slide_block_to_color_target" "slide_block_to_color_target" "reach_and_drag" "reach_and_drag" "close_jar" "close_jar" "light_bulb_in" "light_bulb_in")
L1_variations=(0 3 4 0 0 0 0 0 0 2 0 2 7 8 9 11 30 36 39 0 3 0 1 0 1 14 18 15 16 17 19)
num_episodes=100

# ----------------- L1 training dataset -----------------
microstep_data_dir=$data_dir/train
for i in "${!tasks[@]}"; do
  task="${tasks[$i]}"
  variation="${variations[$i]}"
  echo "Process task:  $task$variation"
  python utils/generate_gembench_data.py \
      --microstep_data_dir ${microstep_data_dir} \
      --task ${L1_task} --variation_id ${L1_variation} --seed ${seed} \
      --image_size ${img_size} --renderer opengl \
      --episodes_per_task ${num_episodes} \
      --live_demos
done

# ----------------- L1 validation dataset -----------------
microstep_data_dir=$data_dir/val

for i in "${!tasks[@]}"; do
  task="${tasks[$i]}"
  variation="${variations[$i]}"
  echo "Process task:  $task$variation"
  python utils/generate_gembench_data.py \
      --microstep_data_dir ${microstep_data_dir} \
      --task ${L1_task} --variation_id ${L1_variation} --seed ${seed} \
      --image_size ${img_size} --renderer opengl \
      --episodes_per_task ${num_episodes} \
      --live_demos
done

# ----------------- L1 test dataset -----------------
microstep_data_dir=$data_dir/test

for i in "${!tasks[@]}"; do
  task="${tasks[$i]}"
  variation="${variations[$i]}"
  echo "Process task:  $task$variation"
  python utils/generate_gembench_data.py \
      --microstep_data_dir ${microstep_data_dir} \
      --task ${L1_task} --variation_id ${L1_variation} --seed ${seed} \
      --image_size ${img_size} --renderer opengl \
      --episodes_per_task ${num_episodes} \
      --live_demos
done

# ----------------- L2 test dataset -----------------
L2_tasks=("push_button" "push_button" "push_button" "pick_and_lift" "pick_and_lift" "pick_and_lift" "pick_up_cup" "pick_up_cup" "pick_up_cup" "stack_blocks" "stack_blocks" "stack_blocks"
"slide_block_to_color_target" "slide_block_to_color_target" "reach_and_drag" "reach_and_drag" "put_cube_in_safe" "close_jar" "close_jar" "light_bulb_in" "light_bulb_in" "lamp_on"
"pick_and_lift_cylinder" "pick_and_lift_star" "pick_and_lift_moon" "pick_and_lift_toy" "put_groceries_in_cupboard" "put_groceries_in_cupboard")
L2_variations=(13 15 17 14 16 18 10 12 13 24 27 33 2 3 5 7 0 3 4 1 2 0 0 0 0 0 7 8)
num_episodes=20

microstep_data_dir=$data_dir/test

for i in "${!tasks[@]}"; do
  task="${tasks[$i]}"
  variation="${variations[$i]}"
  echo "Process task:  $task$variation"
  python utils/generate_gembench_data.py \
      --microstep_data_dir ${microstep_data_dir} \
      --task ${L2_task} --variation_id ${L2_variation} --seed ${seed} \
      --image_size ${img_size} --renderer opengl \
      --episodes_per_task ${num_episodes} \
      --live_demos
done

# ----------------- L3 test dataset -----------------
L3_tasks=("open_drawer_long" "open_drawer_long" "open_drawer_long" "open_drawer_long" "close_fridge2" "close_laptop_lid2" "close_microwave2" "open_door2"
"open_box2" "open_drawer2" "open_drawer3" "close_door" "close_box" "toilet_seat_up" "open_fridge" "open_laptop_lid" "open_microwave" "put_money_in_safe"
"open_drawer" "close_drawer" "close_grill")
L3_variations=(0 1 2 3 0 0 0 0 0 0 0 0 0 0 0 0 0 2 1 0 0)
num_episodes=20

microstep_data_dir=$data_dir/test
for i in "${!tasks[@]}"; do
  task="${tasks[$i]}"
  variation="${variations[$i]}"
  echo "Process task:  $task$variation"
  python utils/generate_gembench_data.py \
      --microstep_data_dir ${microstep_data_dir} \
      --task ${L3_task} --variation_id ${L3_variation} --seed ${seed} \
      --image_size ${img_size} --renderer opengl \
      --episodes_per_task ${num_episodes} \
      --live_demos
done

# ----------------- L4 test dataset -----------------
tasks=("push_buttons4" "push_buttons4" "push_buttons4" "take_shoes_out_of_box" "put_items_in_drawer" "put_items_in_drawer" "put_items_in_drawer"
"tower4" "tower4" "stack_cups" "stack_cups" "put_all_groceries_in_cupboard")
variations=(1 2 3 0 0 2 4 1 3 0 3 0)
num_episodes=20

microstep_data_dir=$data_dir/test
for i in "${!tasks[@]}"; do
  task="${tasks[$i]}"
  variation="${variations[$i]}"
  echo "Process task:  $task$variation"
  python utils/generate_gembench_data.py \
      --microstep_data_dir ${microstep_data_dir} \
      --task ${L4_task} --variation_id ${L4_variation} --seed ${seed} \
      --image_size ${img_size} --renderer opengl \
      --episodes_per_task ${num_episodes} \
      --live_demos
done