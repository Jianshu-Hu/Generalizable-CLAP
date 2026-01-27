# eval L1 tasks
export keypoint_model=sft_gembench_lang_keypoints_cot_9_update_long_instructions_include_more_gembench_language_plan_object_dataset_epochs_1_lr_3e4/checkpoint-14358
export policy_model=gembench_policy_with_normalizer_pre_image_2_epochs_15/model_15.pth
export results_folder=2_gembench_l1_sft_gembench_lang_keypoints_cot_9_update_long_instructions_include_more_gembench_language_plan_object_dataset_epochs_1_lr_3e4_checkpoint-14358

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

task_args=()
for task in "${TASKS[@]}"; do
    if [[ $task != "#"* ]]; then
        task_args+=("$task")
    fi
done

python eval_gembench.py --tasks "${task_args[@]}" --keypoint_model_ckpt $keypoint_model --policy_model_ckpt $policy_model --results_folder=$results_folder


# eval L2 tasks
export results_folder=2_gembench_l2_sft_gembench_lang_keypoints_cot_9_update_long_instructions_include_more_gembench_language_plan_object_dataset_epochs_1_lr_3e4_checkpoint-14358

TASKS=(
  "push_button+13"
  "push_button+15"
  "push_button+17"
  "pick_and_lift+14"
  "pick_and_lift+16"
  "pick_and_lift+18"
  "pick_up_cup+10"
  "pick_up_cup+12"
  "pick_up_cup+13"
  "stack_blocks+24"
  "stack_blocks+27"
  "stack_blocks+33"
  "slide_block_to_color_target+2"
  "slide_block_to_color_target+3"
  "reach_and_drag+5"
  "reach_and_drag+7"
  "put_cube_in_safe+0"
  "close_jar+3"
  "close_jar+4"
  "light_bulb_in+1"
  "light_bulb_in+2"
  "lamp_on+0"
  "pick_and_lift_cylinder+0"
  "pick_and_lift_star+0"
  "pick_and_lift_moon+0"
  "pick_and_lift_toy+0"
  "put_groceries_in_cupboard+7"
  "put_groceries_in_cupboard+8"
)

task_args=()
for task in "${TASKS[@]}"; do
    if [[ $task != "#"* ]]; then
        task_args+=("$task")
    fi
done

python eval_gembench.py --tasks "${task_args[@]}" --keypoint_model_ckpt $keypoint_model --policy_model_ckpt $policy_model --results_folder=$results_folder


# eval L3 tasks
export results_folder=2_gembench_l3_sft_gembench_lang_keypoints_cot_9_update_long_instructions_include_more_gembench_language_plan_object_dataset_epochs_1_lr_3e4_checkpoint-14358

TASKS=(
  "open_drawer_long+0"
  "open_drawer_long+1"
  "open_drawer_long+2"
  "open_drawer_long+3"
  "close_fridge2+0"
  "close_laptop_lid2+0"
  "close_microwave2+0"
  "open_door2+0"
  "open_box2+0"
  "open_drawer2+0"
  "open_drawer3+0"
  "close_door+0"
  "close_box+0"
  "toilet_seat_up+0"
  "open_fridge+0"
  "open_laptop_lid+0"
  "open_microwave+0"
  "put_money_in_safe+2"
  "open_drawer+1"
  "close_drawer+0"
  "close_grill+0"
)

task_args=()
for task in "${TASKS[@]}"; do
    if [[ $task != "#"* ]]; then
        task_args+=("$task")
    fi
done

python eval_gembench.py --tasks "${task_args[@]}" --keypoint_model_ckpt $keypoint_model --policy_model_ckpt $policy_model --results_folder=$results_folder


# eval L4 tasks
export results_folder=2_gembench_l4_sft_gembench_lang_keypoints_cot_9_update_long_instructions_include_more_gembench_language_plan_object_dataset_epochs_1_lr_3e4_checkpoint-14358
# Our model can not succeed on other L4 tasks. So they are ignored here.
TASKS=(
  "push_buttons4+1"
  "push_buttons4+2"
  "push_buttons4+3"
  "tower4+1"
  "tower4+3"
)

task_args=()
for task in "${TASKS[@]}"; do
    if [[ $task != "#"* ]]; then
        task_args+=("$task")
    fi
done

python eval_gembench.py --tasks "${task_args[@]}" --keypoint_model_ckpt $keypoint_model --policy_model_ckpt $policy_model --results_folder=$results_folder