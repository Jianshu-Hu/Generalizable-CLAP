
#!/bin/bash

cd VLM-finetune

export COPPELIASIM_ROOT=/xx/CoppeliaSim_Player_V4_1_0_Ubuntu20_04 # update this dir
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$COPPELIASIM_ROOT
export QT_QPA_PLATFORM_PLUGIN_PATH=$COPPELIASIM_ROOT
Xvfb :0 -screen 0 1024x768x24 +extension GLX +render -noreset & export DISPLAY=:0

python utils/dataset_generator.py \
    --tasks 'put_item_in_drawer','reach_and_drag','turn_tap','slide_block_to_color_target','open_drawer','put_groceries_in_cupboard','place_shape_in_shape_sorter','put_money_in_safe','push_buttons','close_jar','stack_blocks','place_cups','place_wine_at_rack_location','light_bulb_in','sweep_to_dustpan_of_size','insert_onto_square_peg','meat_off_grill','stack_cups' \
    --variations -1 \
    --image_size '128','128' \
    --save_path 'data/train' \
    --renderer 'opengl' \
    --processes 16  \
    --episodes_per_task 100

python utils/dataset_generator.py \
    --tasks 'put_item_in_drawer','reach_and_drag','turn_tap','slide_block_to_color_target','open_drawer','put_groceries_in_cupboard','place_shape_in_shape_sorter','put_money_in_safe','push_buttons','close_jar','stack_blocks','place_cups','place_wine_at_rack_location','light_bulb_in','sweep_to_dustpan_of_size','insert_onto_square_peg','meat_off_grill','stack_cups' \
    --variations -1 \
    --image_size '128','128' \
    --save_path 'data/val' \
    --renderer 'opengl' \
    --processes 16  \
    --episodes_per_task 25

python utils/dataset_generator.py \
    --tasks 'put_item_in_drawer','reach_and_drag','turn_tap','slide_block_to_color_target','open_drawer','put_groceries_in_cupboard','place_shape_in_shape_sorter','put_money_in_safe','push_buttons','close_jar','stack_blocks','place_cups','place_wine_at_rack_location','light_bulb_in','sweep_to_dustpan_of_size','insert_onto_square_peg','meat_off_grill','stack_cups' \
    --variations -1 \
    --image_size '128','128' \
    --save_path 'data/test' \
    --renderer 'opengl' \
    --processes 16  \
    --episodes_per_task 25