import os
import copy
import config
import json
from string import Template
import random
import re
import torch

# set the name of the dataset
def dataset_name(data_dir, task_name, args, val=False):
    assert args.data_type in ['lang_plan', 'multi_view_lang_plan', 'keypoints', 'lang_keypoints']
    if (hasattr(args, 'prepare_val') and args.prepare_val) or val:
        output_data_name = f'variation{args.task_variation}_val_{args.data_type}'
        dir_name = 'val'
    else:
        output_data_name = f'variation{args.task_variation}_{args.data_type}'
        dir_name = 'train'

    if not val and hasattr(args, 'num_episodes') and args.num_episodes != 100:
        output_data_name += f'_{args.num_episodes}_episodes'
    if hasattr(args, 'lang_level') and args.lang_level != 1:
        output_data_name += f'_lang_level_{args.lang_level}'
    if hasattr(args, 'cot') and args.cot > 0:
        output_data_name += f'_cot_{args.cot}'
    if val:
        output_data_name += f'_sampling_2'
    else:
        if hasattr(args, 'sampling_method') and args.sampling_method != 0:
            output_data_name += f'_sampling_{args.sampling_method}'
    if val:
        output_data_name += f'_aug_3'
    else:
        if hasattr(args, 'aug_num') and args.aug_num >= 1:
            output_data_name += f'_aug_{args.aug_num}'
    if hasattr(args, 'lang_aug') and not args.lang_aug:
        output_data_name += f'_wo_lang_aug'

    if args.data_type == 'lang_plan':
        data_filename = data_dir + f'/{dir_name}/' + task_name + f"/{output_data_name}.jsonl"
    elif args.data_type in ['multi_view_lang_plan', 'keypoints', 'lang_keypoints']:
        data_filename  = data_dir + f'/{dir_name}/' + task_name + f'/{output_data_name}/'
    return data_filename

# according to the keypoints, choose the indices of frames used for training
def sampling_data_idx(sampling_method, num_time_steps, episode_keypoints, aug_num=0):
    if aug_num == 0:
        # use a weight to balance different tasks of different number of keypoints
        aug_num = int(20/(len(episode_keypoints)**0.3))
    if sampling_method == 0:
        # one sample per time index
        sample_idx = list(range(num_time_steps))*aug_num
    elif sampling_method == 1:
        # every k sample and keypoints
        prev_key_idx = copy.deepcopy(episode_keypoints)
        prev_key_idx.pop()
        prev_key_idx.insert(0, 0)
        k = 10
        sample_idx = prev_key_idx*aug_num
        for _ in range(aug_num):
            start = random.randint(0, episode_keypoints[0]-1)
            sample_idx += list(range(start, num_time_steps, k))
    elif sampling_method == 2:
        # keypoint only
        sample_idx = copy.deepcopy(episode_keypoints)
        sample_idx.pop()
        sample_idx.insert(0, 0)
        sample_idx = sample_idx*aug_num
    elif sampling_method == 3:
        # remove several samples right before the keypoints to avoid wrong predictions.
        time_idx_bias = 3
        sample_idx = []
        for _idx in range(num_time_steps):
            exclude = False
            for keyp in episode_keypoints:
                if keyp - time_idx_bias <= _idx < keyp:
                    exclude = True
                    break
            if not exclude:
                sample_idx.append(_idx)
        sample_idx = sample_idx*aug_num
    elif sampling_method == 4:
        # only add samples right after the keypoints to avoid wrong predictions.
        one_step_before_keypoint = copy.deepcopy(episode_keypoints)
        one_step_before_keypoint.pop()
        one_step_before_keypoint.insert(0, 0)

        time_idx_bias = 5
        sample_idx = []
        for idx, _idx in enumerate(one_step_before_keypoint):
            for bias in range(time_idx_bias):
                if _idx+bias < (_idx+episode_keypoints[idx])/2:
                    sample_idx.append(_idx + bias)
        sample_idx = sample_idx*aug_num
    else:
        raise ValueError('Not Implemented')
    print(f'use these samples for generating the training data: {sample_idx}')
    return sample_idx

# decompose the high-level language goal into low-level step language instruction.
def low_level_instruction(lang_goal, task_name, lang_level, num_episodes_keypoints=0, lang_aug=True):
    data_name = f'utils/level_{lang_level}_step_instructions.jsonl'
    combined_dict = {}
    with open(data_name, "r") as f:
        for line in f:
            entry = json.loads(line)
            combined_dict.update(entry)

    low_level_instructions = []
    if task_name == 'stack_cups':
        colors = [lang_goal.split()[2], lang_goal.split()[6], lang_goal.split()[-2]]
        for step in range(len(combined_dict[task_name])):
            all_step_variations = combined_dict[task_name][step]
            if lang_aug:
                low_level_instructions.append(
                    Template(random.choice(all_step_variations)).safe_substitute(colors0=colors[0], colors1=colors[1],
                                                                                 colors2=colors[2]))
            else:
                low_level_instructions.append(
                    Template(all_step_variations[0]).safe_substitute(colors0=colors[0], colors1=colors[1],
                                                                                 colors2=colors[2]))
    elif task_name == 'stack_four_cups':
        colors = [lang_goal.split()[2], lang_goal.split()[6], lang_goal.split()[10], lang_goal.split()[-2]]
        for step in range(len(combined_dict[task_name])):
            all_step_variations = combined_dict[task_name][step]
            if lang_aug:
                low_level_instructions.append(
                    Template(random.choice(all_step_variations)).safe_substitute(colors0=colors[0], colors1=colors[1],
                                                                                 colors2=colors[2], colors3=colors[3]))
            else:
                low_level_instructions.append(
                    Template(all_step_variations[0]).safe_substitute(colors0=colors[0], colors1=colors[1],
                                                                                 colors2=colors[2], colors3=colors[3]))
    elif task_name == 'insert_onto_square_peg':
        color = lang_goal.split()[-2]
        for step in range(len(combined_dict[task_name])):
            all_step_variations = combined_dict[task_name][step]
            if lang_aug:
                low_level_instructions.append(
                    Template(random.choice(all_step_variations)).safe_substitute(color=color))
            else:
                low_level_instructions.append(
                    Template(all_step_variations[0]).safe_substitute(color=color))
    elif task_name == 'open_drawer':
        option = lang_goal.split()[-2]
        for step in range(len(combined_dict[task_name])):
            all_step_variations = combined_dict[task_name][step]
            if lang_aug:
                low_level_instructions.append(
                    Template(random.choice(all_step_variations)).safe_substitute(option=option))
            else:
                low_level_instructions.append(
                    Template(all_step_variations[0]).safe_substitute(option=option))
    elif task_name == 'basketball_in_hoop':
        for step in range(len(combined_dict[task_name])):
            all_step_variations = combined_dict[task_name][step]
            if lang_aug:
                low_level_instructions.append(random.choice(all_step_variations))
            else:
                low_level_instructions.append(all_step_variations[0])
    elif task_name == 'close_box':
        for step in range(len(combined_dict[task_name])):
            all_step_variations = combined_dict[task_name][step]
            if lang_aug:
                low_level_instructions.append(random.choice(all_step_variations))
            else:
                low_level_instructions.append(all_step_variations[0])
    elif task_name == 'empty_dishwasher':
        for step in range(len(combined_dict[task_name])):
            all_step_variations = combined_dict[task_name][step]
            if lang_aug:
                low_level_instructions.append(random.choice(all_step_variations))
            else:
                low_level_instructions.append(all_step_variations[0])
    elif task_name == 'meat_on_grill':
        meat = lang_goal.split()[2]
        for step in range(len(combined_dict[task_name])):
            all_step_variations = combined_dict[task_name][step]
            if lang_aug:
                low_level_instructions.append(
                    Template(random.choice(all_step_variations)).safe_substitute(meat=meat))
            else:
                low_level_instructions.append(
                    Template(all_step_variations[0]).safe_substitute(meat=meat))
    elif task_name == 'place_wine_at_rack_location':
        location = lang_goal.split()[6]
        for step in range(len(combined_dict[task_name])):
            all_step_variations = combined_dict[task_name][step]
            if lang_aug:
                low_level_instructions.append(
                    Template(random.choice(all_step_variations)).safe_substitute(location=location))
            else:
                low_level_instructions.append(
                    Template(all_step_variations[0]).safe_substitute(location=location))
    elif task_name == 'put_money_in_safe':
        location = lang_goal.split()[-2]
        for step in range(len(combined_dict[task_name])):
            all_step_variations = combined_dict[task_name][step]
            if lang_aug:
                low_level_instructions.append(
                    Template(random.choice(all_step_variations)).safe_substitute(location=location))
            else:
                low_level_instructions.append(
                    Template(all_step_variations[0]).safe_substitute(location=location))
    elif task_name == 'reach_and_drag':
        color = lang_goal.split()[-2]
        for step in range(len(combined_dict[task_name])):
            all_step_variations = combined_dict[task_name][step]
            if lang_aug:
                low_level_instructions.append(
                    Template(random.choice(all_step_variations)).safe_substitute(color=color))
            else:
                low_level_instructions.append(
                    Template(all_step_variations[0]).safe_substitute(color=color))
    elif task_name == 'setup_chess':
        if lang_goal.split()[2] == 'remaining':
            task_name_tmp = 'setup_chess_1'
        elif lang_goal.split()[2] == '2':
            task_name_tmp = 'setup_chess_2'
        elif lang_goal.split()[2] == '3':
            task_name_tmp = 'setup_chess_3'
        for step in range(len(combined_dict[task_name_tmp])):
            all_step_variations = combined_dict[task_name_tmp][step]
            if lang_aug:
                low_level_instructions.append(random.choice(all_step_variations))
            else:
                low_level_instructions.append(all_step_variations[0])
    elif task_name == 'slide_block_to_target':
        for step in range(len(combined_dict[task_name])):
            all_step_variations = combined_dict[task_name][step]
            if lang_aug:
                low_level_instructions.append(random.choice(all_step_variations))
            else:
                low_level_instructions.append(all_step_variations[0])
    elif task_name == 'turn_oven_on':
        for step in range(len(combined_dict[task_name])):
            all_step_variations = combined_dict[task_name][step]
            if lang_aug:
                low_level_instructions.append(random.choice(all_step_variations))
            else:
                low_level_instructions.append(all_step_variations[0])
    elif task_name == 'close_laptop_lid':
        for step in range(len(combined_dict[task_name])):
            all_step_variations = combined_dict[task_name][step]
            if lang_aug:
                low_level_instructions.append(random.choice(all_step_variations))
            else:
                low_level_instructions.append(all_step_variations[0])
    elif task_name == 'scoop_with_spatula':
        for step in range(len(combined_dict[task_name])):
            all_step_variations = combined_dict[task_name][step]
            if lang_aug:
                low_level_instructions.append(random.choice(all_step_variations))
            else:
                low_level_instructions.append(all_step_variations[0])
    elif task_name == 'get_ice_from_fridge':
        for step in range(len(combined_dict[task_name])):
            all_step_variations = combined_dict[task_name][step]
            if lang_aug:
                low_level_instructions.append(random.choice(all_step_variations))
            else:
                low_level_instructions.append(all_step_variations[0])
    elif task_name == 'straighten_rope':
        for step in range(len(combined_dict[task_name])):
            all_step_variations = combined_dict[task_name][step]
            if lang_aug:
                low_level_instructions.append(random.choice(all_step_variations))
            else:
                low_level_instructions.append(all_step_variations[0])
    elif task_name == 'close_jar':
        color = lang_goal.split()[-2]
        for step in range(len(combined_dict[task_name])):
            all_step_variations = combined_dict[task_name][step]
            if lang_aug:
                low_level_instructions.append(
                    Template(random.choice(all_step_variations)).safe_substitute(color=color))
            else:
                low_level_instructions.append(
                    Template(all_step_variations[0]).safe_substitute(color=color))
    elif task_name == 'meat_off_grill':
        meat = lang_goal.split()[2]
        for step in range(len(combined_dict[task_name])):
            all_step_variations = combined_dict[task_name][step]
            if lang_aug:
                low_level_instructions.append(
                    Template(random.choice(all_step_variations)).safe_substitute(meat=meat))
            else:
                low_level_instructions.append(
                    Template(all_step_variations[0]).safe_substitute(meat=meat))
    elif task_name == 'place_cups':
        if lang_goal.split()[1] == '1':
            task_name_tmp = 'place_cups_1'
        elif lang_goal.split()[1] == '2':
            task_name_tmp = 'place_cups_2'
        elif lang_goal.split()[1] == '3':
            task_name_tmp = 'place_cups_3'
        for step in range(len(combined_dict[task_name_tmp])):
            all_step_variations = combined_dict[task_name_tmp][step]
            if lang_aug:
                low_level_instructions.append(random.choice(all_step_variations))
            else:
                low_level_instructions.append(all_step_variations[0])
    elif task_name == 'push_button':
        task_name_tmp = 'push_buttons_1'
        colors0 = lang_goal.split()[2]
        for step in range(len(combined_dict[task_name_tmp])):
            all_step_variations = combined_dict[task_name_tmp][step]
            if lang_aug:
                low_level_instructions.append(
                    Template(random.choice(all_step_variations)).safe_substitute(colors0=colors0))
            else:
                low_level_instructions.append(
                    Template(all_step_variations[0]).safe_substitute(colors0=colors0))
    elif task_name == 'push_buttons':
        if len(lang_goal.split()) == 4:
            task_name_tmp = 'push_buttons_1'
            colors0 = lang_goal.split()[2]
            for step in range(len(combined_dict[task_name_tmp])):
                all_step_variations = combined_dict[task_name_tmp][step]
                if lang_aug:
                    low_level_instructions.append(
                        Template(random.choice(all_step_variations)).safe_substitute(colors0=colors0))
                else:
                    low_level_instructions.append(
                        Template(all_step_variations[0]).safe_substitute(colors0=colors0))
        elif len(lang_goal.split()) == 9:
            task_name_tmp = 'push_buttons_2'
            colors0 = lang_goal.split()[2]
            colors1 = lang_goal.split()[7]
            for step in range(len(combined_dict[task_name_tmp])):
                all_step_variations = combined_dict[task_name_tmp][step]
                if lang_aug:
                    low_level_instructions.append(
                        Template(random.choice(all_step_variations)).safe_substitute(colors0=colors0, colors1=colors1))
                else:
                    low_level_instructions.append(
                        Template(all_step_variations[0]).safe_substitute(colors0=colors0, colors1=colors1))
        elif len(lang_goal.split()) == 14:
            task_name_tmp = 'push_buttons_3'
            colors0 = lang_goal.split()[2]
            colors1 = lang_goal.split()[7]
            colors2 = lang_goal.split()[12]
            for step in range(len(combined_dict[task_name_tmp])):
                all_step_variations = combined_dict[task_name_tmp][step]
                if lang_aug:
                    low_level_instructions.append(
                        Template(random.choice(all_step_variations)).safe_substitute(colors0=colors0, colors1=colors1,
                                                                               colors2=colors2))
                else:
                    low_level_instructions.append(
                        Template(all_step_variations[0]).safe_substitute(colors0=colors0, colors1=colors1,
                                                                               colors2=colors2))
    elif task_name == 'put_groceries_in_cupboard':
        match = re.search(r'the (.*?) in', lang_goal)
        item = match.group(1)
        for step in range(len(combined_dict[task_name])):
            all_step_variations = combined_dict[task_name][step]
            if lang_aug:
                low_level_instructions.append(
                    Template(random.choice(all_step_variations)).safe_substitute(item=item))
            else:
                low_level_instructions.append(
                    Template(all_step_variations[0]).safe_substitute(item=item))
    elif task_name == 'put_item_in_drawer':
        option = lang_goal.split()[-2]
        for step in range(len(combined_dict[task_name])):
            all_step_variations = combined_dict[task_name][step]
            if lang_aug:
                low_level_instructions.append(
                    Template(random.choice(all_step_variations)).safe_substitute(option=option))
            else:
                low_level_instructions.append(
                    Template(all_step_variations[0]).safe_substitute(option=option))
    elif task_name == 'light_bulb_in':
        color = lang_goal.split()[-3]
        for step in range(len(combined_dict[task_name])):
            all_step_variations = combined_dict[task_name][step]
            if lang_aug:
                low_level_instructions.append(
                    Template(random.choice(all_step_variations)).safe_substitute(color=color))
            else:
                low_level_instructions.append(
                    Template(all_step_variations[0]).safe_substitute(color=color))
    elif task_name == 'slide_block_to_color_target':
        color = lang_goal.split()[-2]
        if num_episodes_keypoints == 2:
            task_name_tmp = 'slide_block_to_color_target_1'
        elif num_episodes_keypoints == 5:
            task_name_tmp = 'slide_block_to_color_target_2'
        else:
            task_name_tmp = 'slide_block_to_color_target_2'
        for step in range(len(combined_dict[task_name_tmp])):
            all_step_variations = combined_dict[task_name_tmp][step]
            if lang_aug:
                low_level_instructions.append(
                    Template(random.choice(all_step_variations)).safe_substitute(color=color))
            else:
                low_level_instructions.append(
                    Template(all_step_variations[0]).safe_substitute(color=color))
    elif task_name == 'place_shape_in_shape_sorter':
        match = re.search(r'the (.*?) in', lang_goal)
        item = match.group(1)
        for step in range(len(combined_dict[task_name])):
            all_step_variations = combined_dict[task_name][step]
            if lang_aug:
                low_level_instructions.append(
                    Template(random.choice(all_step_variations)).safe_substitute(item=item))
            else:
                low_level_instructions.append(
                    Template(all_step_variations[0]).safe_substitute(item=item))
    elif task_name == 'stack_blocks':
        color = lang_goal.split()[-2]
        if lang_goal.split()[1] == "2":
            task_name_tmp = 'stack_blocks_2'
        elif lang_goal.split()[1] == "3":
            task_name_tmp = 'stack_blocks_3'
        elif lang_goal.split()[1] == "4":
            task_name_tmp = 'stack_blocks_4'
        for step in range(len(combined_dict[task_name_tmp])):
            all_step_variations = combined_dict[task_name_tmp][step]
            if lang_aug:
                low_level_instructions.append(
                    Template(random.choice(all_step_variations)).safe_substitute(color=color))
            else:
                low_level_instructions.append(
                    Template(all_step_variations[0]).safe_substitute(color=color))
    elif task_name == 'sweep_to_dustpan_of_size':
        size = lang_goal.split()[-2]
        if num_episodes_keypoints == 4:
            task_name_tmp = 'sweep_to_dustpan_of_size_1'
        elif num_episodes_keypoints == 5:
            task_name_tmp = 'sweep_to_dustpan_of_size_2'
        else:
            task_name_tmp = 'sweep_to_dustpan_of_size_2'
        for step in range(len(combined_dict[task_name_tmp])):
            all_step_variations = combined_dict[task_name_tmp][step]
            if lang_aug:
                low_level_instructions.append(
                    Template(random.choice(all_step_variations)).safe_substitute(size=size))
            else:
                low_level_instructions.append(
                    Template(all_step_variations[0]).safe_substitute(size=size))
    elif task_name == 'turn_tap':
        direction = lang_goal.split()[-2]
        for step in range(len(combined_dict[task_name])):
            all_step_variations = combined_dict[task_name][step]
            if lang_aug:
                low_level_instructions.append(
                    Template(random.choice(all_step_variations)).safe_substitute(direction=direction))
            else:
                low_level_instructions.append(
                    Template(all_step_variations[0]).safe_substitute(direction=direction))
    elif task_name == 'move_hanger':
        for step in range(len(combined_dict[task_name])):
            all_step_variations = combined_dict[task_name][step]
            if lang_aug:
                low_level_instructions.append(random.choice(all_step_variations))
            else:
                low_level_instructions.append(all_step_variations[0])
    elif task_name == 'hockey':
        for step in range(len(combined_dict[task_name])):
            all_step_variations = combined_dict[task_name][step]
            if lang_aug:
                low_level_instructions.append(random.choice(all_step_variations))
            else:
                low_level_instructions.append(all_step_variations[0])
    elif task_name == 'close_fridge':
        for step in range(len(combined_dict[task_name])):
            all_step_variations = combined_dict[task_name][step]
            if lang_aug:
                low_level_instructions.append(random.choice(all_step_variations))
            else:
                low_level_instructions.append(all_step_variations[0])
    elif task_name == 'wipe_desk':
        for step in range(len(combined_dict[task_name])):
            all_step_variations = combined_dict[task_name][step]
            if lang_aug:
                low_level_instructions.append(random.choice(all_step_variations))
            else:
                low_level_instructions.append(all_step_variations[0])
    elif task_name == 'close_microwave':
        for step in range(len(combined_dict[task_name])):
            all_step_variations = combined_dict[task_name][step]
            if lang_aug:
                low_level_instructions.append(random.choice(all_step_variations))
            else:
                low_level_instructions.append(all_step_variations[0])
    elif task_name == 'open_door':
        for step in range(len(combined_dict[task_name])):
            all_step_variations = combined_dict[task_name][step]
            if lang_aug:
                low_level_instructions.append(random.choice(all_step_variations))
            else:
                low_level_instructions.append(all_step_variations[0])
    elif task_name == 'open_box':
        for step in range(len(combined_dict[task_name])):
            all_step_variations = combined_dict[task_name][step]
            if lang_aug:
                low_level_instructions.append(random.choice(all_step_variations))
            else:
                low_level_instructions.append(all_step_variations[0])
    elif task_name == 'pick_and_lift':
        color = lang_goal.split()[3]
        for step in range(len(combined_dict[task_name])):
            all_step_variations = combined_dict[task_name][step]
            if lang_aug:
                low_level_instructions.append(
                    Template(random.choice(all_step_variations)).safe_substitute(color=color))
            else:
                low_level_instructions.append(
                    Template(all_step_variations[0]).safe_substitute(color=color))
    elif task_name == 'pick_up_cup':
        color = lang_goal.split()[3]
        for step in range(len(combined_dict[task_name])):
            all_step_variations = combined_dict[task_name][step]
            if lang_aug:
                low_level_instructions.append(
                    Template(random.choice(all_step_variations)).safe_substitute(color=color))
            else:
                low_level_instructions.append(
                    Template(all_step_variations[0]).safe_substitute(color=color))
    else:
        raise ValueError('not implemented')

    return low_level_instructions

# create the response for chain-of-thought data.
def cot_reasoning(lang_goal, task_name, lang_level, cot_type, step_lang, keypoints):
    if task_name == 'stack_cups':
        colors = [lang_goal.split()[2], lang_goal.split()[6], lang_goal.split()[-2]]
        if lang_level == 1:
            if cot_type == 2:
                scene_description = f'There are {colors[0]}, {colors[1]}, {colors[2]} cups in the scene. Currently,'
                step_process = [
                    f"the gripper is far away from the {colors[0]} cup.",
                    f"the gripper is close to the {colors[0]} cup but has not grasped the {colors[0]} cup.",
                    f"the arm has grasped the {colors[0]} cup.",
                    f"the {colors[0]} cup is lifted but is not above the {colors[2]} cup.",
                    f"the {colors[0]} cup is well aligned with the {colors[2]} cup",
                    f"the {colors[0]} cup has been stacked on the {colors[2]} cup. The {colors[1]} cup has not been stacked.",
                    f"the gripper is close to the {colors[1]} cup but has not grasped the {colors[0]} cup.",
                    f"the arm has grasped the {colors[1]} cup.",
                    f"the {colors[1]} cup has been lifted but is not above the {colors[2]} cup.",
                    f"the {colors[1]} cup is well aligned with the stack."]
                step_answer = f' So, to solve the task, the next step is {step_lang}'
                keypoint_answer = (f' In the multi-view images, the keypoints related to this next step are relatively '
                                   f'{keypoints[0]}, {keypoints[1]}, {keypoints[2]}.')

                final_cot = [scene_description + _step + step_answer + keypoint_answer for _step in step_process]

    return final_cot


def keypoint_data(args, lang_goal, step_lang_goal=None,
                  current_step_idx=None, wpt_img_numpy=None, current_wpt_img_numpy=None, current_grip_open=None,
                  obj_img_numpy=None, different_view_path=None, img_bytes_list=None, inference=False):
    if different_view_path is not None:
        # use image path for the images
        images = different_view_path
    else:
        # use image bytes for the images
        images = [{'bytes': img_bytes_list[view], 'path': None} for view in range(len(config.VIEW_NAME))]
    if args.data_type == 'multi_view_lang_plan':
        new_sample = {"messages": [{"role": "user",
                                    "content": "<image><image><image> Here are the different views of"
                                               " the scene where a robot arm trying to " + lang_goal +
                                               ". What is the next step?"}],
                      "images": images}
        if not inference:
            # for creating training data, we need to provide the answer
            new_sample['messages'].append({"role": "assistant",
                                    "content": step_lang_goal})
    elif args.data_type == 'keypoints':
        if args.cot == 1:
            new_sample = {"messages": [{"role": "user",
                                        "content": "<image><image><image> Here are the different views of"
                                                   " the scene where a robot arm trying to " + lang_goal +
                                                   ". What are the keypoints in each view?"}],
                          "images": images}
            if not inference:
                # for creating training data, we need to provide the answer
                new_sample['messages'].append({"role": "assistant",
                                        "content": f'{wpt_img_numpy[0]}, {wpt_img_numpy[1]}, {wpt_img_numpy[2]}'})
        elif args.cot == 2:
            # add the step language goal in the thinking process
            new_sample = {"messages": [{"role": "user",
                                        "content": "<image><image><image> Here are the different views of"
                                                   " the scene where a robot arm trying to " + lang_goal +
                                                   ". What are the keypoints in each view? "
                                                   "Output the thinking process in <think> </think> and final answer"
                                                   " in <answer> </answer> tags."}],
                          "images": images}
            if not inference:
                # for creating training data, we need to provide the answer
                new_sample['messages'].append({"role": "assistant",
                            "content": f"<think> The next step is {step_lang_goal} </think>"
                            f" <answer> The keypoints for next step are {wpt_img_numpy[0]}, {wpt_img_numpy[1]}, {wpt_img_numpy[2]}. </answer>"})
        elif args.cot == 3:
            # add the gripper position and object position in the thinking process
            new_sample = {"messages": [{"role": "user",
                                        "content": "<image><image><image> Here are the different views of"
                                                   " the scene where a robot arm trying to " + lang_goal +
                                                   ". What are the keypoints in each view? "
                                                   "Output the thinking process in <think> </think> and final answer"
                                                   " in <answer> </answer> tags."}],
                          "images": images}
            if not inference:
                # for creating training data, we need to provide the answer
                open = 'open' if current_grip_open == 1 else 'close'
                content = f"<think> The gripper is currently at keypoints"\
                          f" {current_wpt_img_numpy[0]}, {current_wpt_img_numpy[1]}, {current_wpt_img_numpy[2]} and"\
                          f" it is {open}."
                obj_name = object_name(args.task_name, lang_goal)
                for obj_idx in range(len(obj_name)):
                    content += f" The {obj_name[obj_idx]} is currently at keypoints {obj_img_numpy[obj_idx][0]}, {obj_img_numpy[obj_idx][1]}, {obj_img_numpy[obj_idx][2]}."
                content += " </think>"
                content += f" <answer> The keypoints for next step are {wpt_img_numpy[0]}, {wpt_img_numpy[1]}, {wpt_img_numpy[2]} </answer>"
                new_sample['messages'].append({"role": "assistant", "content": content})
        elif args.cot == 4:
            # add the solution for GRPO
            new_sample = {"messages": [{"role": "user",
                                        "content": "<image><image><image> Here are the different views of"
                                                   " the scene where a robot arm trying to " + lang_goal +
                                                   ". What are the keypoints in each view? "
                                                   "Output the thinking process in <think> </think> and final answer"
                                                   " in <answer> </answer> tags."}],
                          "images": images}
            if not inference:
                # for creating training data, we need to provide the answer
                new_sample['solution'] = (f"<answer> The keypoints for next step are"
                                          f" {wpt_img_numpy[0]}, {wpt_img_numpy[1]}, {wpt_img_numpy[2]}. </answer>")
    elif args.data_type == 'lang_keypoints':
        assert args.cot > 0
        if args.cot == 1:
            new_sample = {"messages": [
                {"role": "user",
                 "content": f"<image><image><image> Here are the different views of"
                            f" the scene where a robot arm {lang_goal}."
                            f" What is the next step and "
                            f"what are the keypoints in each view?"}],
                "images": images}
            if not inference:
                # for creating training data, we need to provide the answer
                new_sample['messages'].append({"role": "assistant",
                            "content": f'The next step is {step_lang_goal}'
                            f' And the keypoints for next step are {wpt_img_numpy[0]}, {wpt_img_numpy[1]}, {wpt_img_numpy[2]}'})
        elif args.cot == 2:
            # add gripper and object positions in the thinking process
            new_sample = {"messages": [
                {"role": "user",
                 "content": f"<image><image><image> Here are the different views of"
                            f" the scene where a robot arm {lang_goal}."
                            f" What is the next step and "
                            f"what are the keypoints in each view?"
                            " Output the thinking process in <think> </think> and final answer"
                            " in <answer> </answer> tags."
                 }],
                "images": images}
            if not inference:
                open = 'open' if current_grip_open == 1 else 'close'
                # for creating training data, we need to provide the answer
                content = f"<think> The gripper is currently at keypoints"\
                          f" {current_wpt_img_numpy[0]}, {current_wpt_img_numpy[1]}, {current_wpt_img_numpy[2]} and"\
                          f" it is {open}."
                obj_name = object_name(args.task_name, lang_goal)
                for obj_idx in range(len(obj_name)):
                    content += f" The {obj_name[obj_idx]} is currently at keypoints {obj_img_numpy[obj_idx][0]}, {obj_img_numpy[obj_idx][1]}, {obj_img_numpy[obj_idx][2]}."
                content += ' </think>'
                content += f" <answer> The next step is {step_lang_goal} And the keypoints for next step are {wpt_img_numpy[0]}, {wpt_img_numpy[1]}, {wpt_img_numpy[2]} </answer>"
                new_sample['messages'].append({"role": "assistant", "content": content})
        # elif args.cot == 3:
        #     # add the all sub-step instructions as the task plan or the reasoning process to the thinking process.
        #     new_sample = {"messages": [{"role": "user",
        #                                 "content": f"<image><image><image> Here are the different views of"
        #                                            f" the scene where a robot arm {lang_goal}."
        #                                            f" What is the next step and "
        #                                            f"what are the keypoints in each view?"
        #                                            " Output the thinking process in <think> </think> and final answer"
        #                                            " in <answer> </answer> tags."
        #                                 }],
        #                   "images": images}
        #     if not inference:
        #         cot_reason = cot_reasoning(lang_goal, args.task_name, args.lang_level, args.cot,
        #                                    step_lang_goal, wpt_img_numpy)
        #         # for creating training data, we need to provide the answer
        #         new_sample['messages'].append({"role": "assistant",
        #             "content": f'<think> {cot_reason[current_step_idx]} </think> '
        #                        f'<answer> The next step is {step_lang_goal}'
        #                        f' And the keypoints are {wpt_img_numpy[0]}, {wpt_img_numpy[1]}, {wpt_img_numpy[2]} </answer>'})

    return new_sample


def extract_step_lang_keypoint(args, response):
    if args.data_type == 'keypoints':
        step_lang_goal = None
        # extract keypoints from response
        if args.cot == 1:
            numbers = list(map(int, re.findall(r'\d+', response)))
        else:
            answer = re.search(r'<answer>(.*?)</answer>', response).group(1)
            keypoints = re.search(r"keypoints for next step are (\[.+\])", answer).group(1)
            numbers = list(map(int, re.findall(r'\d+', keypoints)))
    elif args.data_type == 'lang_keypoints':
        # extract step lang goal and keypoints from response
        if args.cot == 1:
            match = re.search(r"The next step is (.*?) And", response)
            step_lang_goal = match.group(1).strip()
            keypoints = re.search(r"keypoints for next step are (\[.+\])", response).group(1)
            numbers = list(map(int, re.findall(r'\d+', keypoints)))
        else:
            answer = re.search(r'<answer>(.*?)</answer>', response).group(1)
            match = re.search(r"The next step is (.*?) And", answer)
            step_lang_goal = match.group(1).strip()
            keypoints = re.search(r"keypoints for next step are (\[.+\])", answer).group(1)
            numbers = list(map(int, re.findall(r'\d+', keypoints)))
    return step_lang_goal, numbers


def keypoint_pose_to_object_pose(task, num_keypoints, keypoint_step, keypoint_pose, current_gripper_pose):
    obj_pose = [[current_gripper_pose]]*num_keypoints
    # extract task-related object pose from the keypoint pose
    if task == "place_cups":
        if num_keypoints == 6:
            obj_pose[0] = [keypoint_pose[1], keypoint_pose[4]]
            obj_pose[1] = [keypoint_pose[1], keypoint_pose[4]]
            obj_pose[2] = [current_gripper_pose, keypoint_pose[4]]
            obj_pose[3] = [current_gripper_pose, keypoint_pose[4]]
            obj_pose[4] = [current_gripper_pose, keypoint_pose[4]]
            obj_pose[5] = [current_gripper_pose, keypoint_pose[4]]
        elif num_keypoints == 12:
            obj_pose[0] = [keypoint_pose[1], keypoint_pose[7], keypoint_pose[4], keypoint_pose[10]]
            obj_pose[1] = [keypoint_pose[1], keypoint_pose[7], keypoint_pose[4], keypoint_pose[10]]
            obj_pose[2] = [current_gripper_pose, keypoint_pose[7], keypoint_pose[4], keypoint_pose[10]]
            obj_pose[3] = [current_gripper_pose, keypoint_pose[7], keypoint_pose[4], keypoint_pose[10]]
            obj_pose[4] = [current_gripper_pose, keypoint_pose[7], keypoint_pose[4], keypoint_pose[10]]
            obj_pose[5] = [current_gripper_pose, keypoint_pose[7], keypoint_pose[4], keypoint_pose[10]]
            obj_pose[6] = [keypoint_pose[5], keypoint_pose[7], keypoint_pose[4], keypoint_pose[10]]
            obj_pose[7] = [keypoint_pose[5], keypoint_pose[7], keypoint_pose[4], keypoint_pose[10]]
            obj_pose[8] = [keypoint_pose[5], current_gripper_pose, keypoint_pose[4], keypoint_pose[10]]
            obj_pose[9] = [keypoint_pose[5], current_gripper_pose, keypoint_pose[4], keypoint_pose[10]]
            obj_pose[10] = [keypoint_pose[5], current_gripper_pose, keypoint_pose[4], keypoint_pose[10]]
            obj_pose[11] = [keypoint_pose[5], current_gripper_pose, keypoint_pose[4], keypoint_pose[10]]
        elif num_keypoints == 18:
            obj_pose[0] = [keypoint_pose[1], keypoint_pose[7], keypoint_pose[13], keypoint_pose[4], keypoint_pose[10], keypoint_pose[16]]
            obj_pose[1] = [keypoint_pose[1], keypoint_pose[7], keypoint_pose[13], keypoint_pose[4], keypoint_pose[10], keypoint_pose[16]]
            obj_pose[2] = [current_gripper_pose, keypoint_pose[7], keypoint_pose[13], keypoint_pose[4], keypoint_pose[10], keypoint_pose[16]]
            obj_pose[3] = [current_gripper_pose, keypoint_pose[7], keypoint_pose[13], keypoint_pose[4], keypoint_pose[10], keypoint_pose[16]]
            obj_pose[4] = [current_gripper_pose, keypoint_pose[7], keypoint_pose[13], keypoint_pose[4], keypoint_pose[10], keypoint_pose[16]]
            obj_pose[5] = [current_gripper_pose, keypoint_pose[7], keypoint_pose[13], keypoint_pose[4], keypoint_pose[10], keypoint_pose[16]]
            obj_pose[6] = [keypoint_pose[5], keypoint_pose[7], keypoint_pose[13], keypoint_pose[4], keypoint_pose[10], keypoint_pose[16]]
            obj_pose[7] = [keypoint_pose[5], keypoint_pose[7], keypoint_pose[13], keypoint_pose[4], keypoint_pose[10], keypoint_pose[16]]
            obj_pose[8] = [keypoint_pose[5], current_gripper_pose, keypoint_pose[13], keypoint_pose[4], keypoint_pose[10], keypoint_pose[16]]
            obj_pose[9] = [keypoint_pose[5], current_gripper_pose, keypoint_pose[13], keypoint_pose[4], keypoint_pose[10], keypoint_pose[16]]
            obj_pose[10] = [keypoint_pose[5], current_gripper_pose, keypoint_pose[13], keypoint_pose[4], keypoint_pose[10], keypoint_pose[16]]
            obj_pose[11] = [keypoint_pose[5], current_gripper_pose, keypoint_pose[13], keypoint_pose[4], keypoint_pose[10], keypoint_pose[16]]
            obj_pose[12] = [keypoint_pose[5], keypoint_pose[11], keypoint_pose[13], keypoint_pose[4], keypoint_pose[10], keypoint_pose[16]]
            obj_pose[13] = [keypoint_pose[5], keypoint_pose[11], keypoint_pose[13], keypoint_pose[4], keypoint_pose[10], keypoint_pose[16]]
            obj_pose[14] = [keypoint_pose[5], keypoint_pose[11], current_gripper_pose, keypoint_pose[4], keypoint_pose[10], keypoint_pose[16]]
            obj_pose[15] = [keypoint_pose[5], keypoint_pose[11], current_gripper_pose, keypoint_pose[4], keypoint_pose[10], keypoint_pose[16]]
            obj_pose[16] = [keypoint_pose[5], keypoint_pose[11], current_gripper_pose, keypoint_pose[4], keypoint_pose[10], keypoint_pose[16]]
            obj_pose[17] = [keypoint_pose[5], keypoint_pose[11], current_gripper_pose, keypoint_pose[4], keypoint_pose[10], keypoint_pose[16]]
    elif task == "stack_cups":
        bias = torch.tensor([[0, 0, 0.1, 0, 0, 0, 0]]).to(keypoint_pose[0].device)
        obj_pose[0] = [keypoint_pose[1], keypoint_pose[6], keypoint_pose[4]-bias]
        obj_pose[1] = [keypoint_pose[1], keypoint_pose[6], keypoint_pose[4]-bias]
        obj_pose[2] = [current_gripper_pose, keypoint_pose[6], keypoint_pose[4]-bias]
        obj_pose[3] = [current_gripper_pose, keypoint_pose[6], keypoint_pose[4]-bias]
        obj_pose[4] = [current_gripper_pose, keypoint_pose[6], keypoint_pose[4]-bias]
        obj_pose[5] = [keypoint_pose[4], keypoint_pose[6], keypoint_pose[4]-bias]
        obj_pose[6] = [keypoint_pose[4], keypoint_pose[6], keypoint_pose[4]-bias]
        obj_pose[7] = [keypoint_pose[4], current_gripper_pose, keypoint_pose[4]-bias]
        obj_pose[8] = [keypoint_pose[4], current_gripper_pose, keypoint_pose[4]-bias]
        obj_pose[9] = [keypoint_pose[4], current_gripper_pose, keypoint_pose[4]-bias]
    elif task == 'push_button':
        obj_pose[0] = [keypoint_pose[1]]
        obj_pose[1] = [keypoint_pose[1]]
    elif task == 'close_fridge':
        obj_pose[0] = [keypoint_pose[0]]
        obj_pose[1] = [current_gripper_pose]
    elif task == 'close_laptop_lid':
        obj_pose[0] = [keypoint_pose[0]]
        obj_pose[1] = [current_gripper_pose]
        obj_pose[2] = [keypoint_pose[1]]
    elif task == 'close_microwave':
        obj_pose[0] = [keypoint_pose[0]]
        obj_pose[1] = [current_gripper_pose]
    elif task == 'open_door':
        obj_pose[0] = [keypoint_pose[1]]
        obj_pose[1] = [keypoint_pose[1]]
        obj_pose[2] = [current_gripper_pose]
        obj_pose[3] = [current_gripper_pose]
    elif task == 'open_box':
        obj_pose[0] = [keypoint_pose[1]]
        obj_pose[1] = [keypoint_pose[1]]
        obj_pose[2] = [current_gripper_pose]
    elif task == 'open_drawer':
        obj_pose[0] = [keypoint_pose[1]]
        obj_pose[1] = [keypoint_pose[1]]
        obj_pose[2] = [current_gripper_pose]
    elif task == 'pick_and_lift':
        obj_pose[0] = [keypoint_pose[1], keypoint_pose[3]]
        obj_pose[1] = [keypoint_pose[1], keypoint_pose[3]]
        obj_pose[2] = [current_gripper_pose, keypoint_pose[3]]
        obj_pose[3] = [current_gripper_pose, keypoint_pose[3]]
    elif task == 'pick_up_cup':
        obj_pose[0] = [keypoint_pose[1]]
        obj_pose[1] = [keypoint_pose[1]]
        obj_pose[2] = [current_gripper_pose]
    elif task == 'stack_blocks':
        bias1 = torch.tensor([[0, 0, 0.02, 0, 0, 0, 0]]).to(keypoint_pose[0].device)
        bias2 = torch.tensor([[0, 0, 0.08, 0, 0, 0, 0]]).to(keypoint_pose[0].device)
        if num_keypoints == 11:
            obj_pose[0] = [keypoint_pose[1], keypoint_pose[7], keypoint_pose[4]-bias2]
            obj_pose[1] = [keypoint_pose[1], keypoint_pose[7], keypoint_pose[4]-bias2]
            obj_pose[2] = [current_gripper_pose, keypoint_pose[7], keypoint_pose[4]-bias2]
            obj_pose[3] = [current_gripper_pose, keypoint_pose[7], keypoint_pose[4]-bias2]
            obj_pose[4] = [current_gripper_pose, keypoint_pose[7], keypoint_pose[4]-bias2]
            obj_pose[5] = [keypoint_pose[4]-bias1, keypoint_pose[7], keypoint_pose[4]-bias2]
            obj_pose[6] = [keypoint_pose[4]-bias1, keypoint_pose[7], keypoint_pose[4]-bias2]
            obj_pose[7] = [keypoint_pose[4]-bias1, keypoint_pose[7], keypoint_pose[4]-bias2]
            obj_pose[8] = [keypoint_pose[4]-bias1, current_gripper_pose, keypoint_pose[4]-bias2]
            obj_pose[9] = [keypoint_pose[4]-bias1, current_gripper_pose, keypoint_pose[4]-bias2]
            obj_pose[10] = [keypoint_pose[4]-bias1, current_gripper_pose, keypoint_pose[4]-bias2]
        elif num_keypoints == 17:
            obj_pose[0] = [keypoint_pose[1], keypoint_pose[7], keypoint_pose[13], keypoint_pose[4]-bias2]
            obj_pose[1] = [keypoint_pose[1], keypoint_pose[7], keypoint_pose[13], keypoint_pose[4]-bias2]
            obj_pose[2] = [current_gripper_pose, keypoint_pose[7], keypoint_pose[13], keypoint_pose[4]-bias2]
            obj_pose[3] = [current_gripper_pose, keypoint_pose[7], keypoint_pose[13], keypoint_pose[4]-bias2]
            obj_pose[4] = [current_gripper_pose, keypoint_pose[7], keypoint_pose[13], keypoint_pose[4]-bias2]
            obj_pose[5] = [keypoint_pose[4]-bias1, keypoint_pose[7], keypoint_pose[13], keypoint_pose[4]-bias2]
            obj_pose[6] = [keypoint_pose[4]-bias1, keypoint_pose[7], keypoint_pose[13], keypoint_pose[4]-bias2]
            obj_pose[7] = [keypoint_pose[4]-bias1, keypoint_pose[7], keypoint_pose[13], keypoint_pose[4]-bias2]
            obj_pose[8] = [keypoint_pose[4]-bias1, current_gripper_pose, keypoint_pose[13], keypoint_pose[4]-bias2]
            obj_pose[9] = [keypoint_pose[4]-bias1, current_gripper_pose, keypoint_pose[13], keypoint_pose[4]-bias2]
            obj_pose[10] = [keypoint_pose[4]-bias1, current_gripper_pose, keypoint_pose[13], keypoint_pose[4]-bias2]
            obj_pose[11] = [keypoint_pose[4]-bias1, keypoint_pose[10]-bias1, keypoint_pose[13], keypoint_pose[4]-bias2]
            obj_pose[12] = [keypoint_pose[4]-bias1, keypoint_pose[10]-bias1, keypoint_pose[13], keypoint_pose[4]-bias2]
            obj_pose[13] = [keypoint_pose[4]-bias1, keypoint_pose[10]-bias1, keypoint_pose[13], keypoint_pose[4]-bias2]
            obj_pose[14] = [keypoint_pose[4]-bias1, keypoint_pose[10]-bias1, current_gripper_pose, keypoint_pose[4]-bias2]
            obj_pose[15] = [keypoint_pose[4]-bias1, keypoint_pose[10]-bias1, current_gripper_pose, keypoint_pose[4]-bias2]
            obj_pose[16] = [keypoint_pose[4]-bias1, keypoint_pose[10]-bias1, current_gripper_pose, keypoint_pose[4]-bias2]
        elif num_keypoints == 23:
            obj_pose[0] = [keypoint_pose[1], keypoint_pose[7], keypoint_pose[13], keypoint_pose[19], keypoint_pose[4]-bias2]
            obj_pose[1] = [keypoint_pose[1], keypoint_pose[7], keypoint_pose[13], keypoint_pose[19], keypoint_pose[4]-bias2]
            obj_pose[2] = [current_gripper_pose, keypoint_pose[7], keypoint_pose[13], keypoint_pose[19], keypoint_pose[4]-bias2]
            obj_pose[3] = [current_gripper_pose, keypoint_pose[7], keypoint_pose[13], keypoint_pose[19], keypoint_pose[4]-bias2]
            obj_pose[4] = [current_gripper_pose, keypoint_pose[7], keypoint_pose[13], keypoint_pose[19], keypoint_pose[4]-bias2]
            obj_pose[5] = [keypoint_pose[4]-bias1, keypoint_pose[7], keypoint_pose[13], keypoint_pose[19], keypoint_pose[4]-bias2]
            obj_pose[6] = [keypoint_pose[4]-bias1, keypoint_pose[7], keypoint_pose[13], keypoint_pose[19], keypoint_pose[4]-bias2]
            obj_pose[7] = [keypoint_pose[4]-bias1, keypoint_pose[7], keypoint_pose[13], keypoint_pose[19], keypoint_pose[4]-bias2]
            obj_pose[8] = [keypoint_pose[4]-bias1, current_gripper_pose, keypoint_pose[13], keypoint_pose[19], keypoint_pose[4]-bias2]
            obj_pose[9] = [keypoint_pose[4]-bias1, current_gripper_pose, keypoint_pose[13], keypoint_pose[19], keypoint_pose[4]-bias2]
            obj_pose[10] = [keypoint_pose[4]-bias1, current_gripper_pose, keypoint_pose[13], keypoint_pose[19], keypoint_pose[4]-bias2]
            obj_pose[11] = [keypoint_pose[4]-bias1, keypoint_pose[10]-bias1, keypoint_pose[13], keypoint_pose[19], keypoint_pose[4]-bias2]
            obj_pose[12] = [keypoint_pose[4]-bias1, keypoint_pose[10]-bias1, keypoint_pose[13], keypoint_pose[19], keypoint_pose[4]-bias2]
            obj_pose[13] = [keypoint_pose[4]-bias1, keypoint_pose[10]-bias1, keypoint_pose[13], keypoint_pose[19], keypoint_pose[4]-bias2]
            obj_pose[14] = [keypoint_pose[4]-bias1, keypoint_pose[10]-bias1, current_gripper_pose, keypoint_pose[19], keypoint_pose[4]-bias2]
            obj_pose[15] = [keypoint_pose[4]-bias1, keypoint_pose[10]-bias1, current_gripper_pose, keypoint_pose[19], keypoint_pose[4]-bias2]
            obj_pose[16] = [keypoint_pose[4]-bias1, keypoint_pose[10]-bias1, current_gripper_pose, keypoint_pose[19], keypoint_pose[4]-bias2]
            obj_pose[17] = [keypoint_pose[4]-bias1, keypoint_pose[10]-bias1, keypoint_pose[16]-bias1, keypoint_pose[19], keypoint_pose[4]-bias2]
            obj_pose[18] = [keypoint_pose[4]-bias1, keypoint_pose[10]-bias1, keypoint_pose[16]-bias1, keypoint_pose[19], keypoint_pose[4]-bias2]
            obj_pose[19] = [keypoint_pose[4]-bias1, keypoint_pose[10]-bias1, keypoint_pose[16]-bias1, keypoint_pose[19], keypoint_pose[4]-bias2]
            obj_pose[20] = [keypoint_pose[4]-bias1, keypoint_pose[10]-bias1, keypoint_pose[16]-bias1, current_gripper_pose, keypoint_pose[4]-bias2]
            obj_pose[21] = [keypoint_pose[4]-bias1, keypoint_pose[10]-bias1, keypoint_pose[16]-bias1, current_gripper_pose, keypoint_pose[4]-bias2]
            obj_pose[22] = [keypoint_pose[4]-bias1, keypoint_pose[10]-bias1, keypoint_pose[16]-bias1, current_gripper_pose, keypoint_pose[4]-bias2]
    elif task == 'put_groceries_in_cupboard':
        obj_pose[0] = [keypoint_pose[1], keypoint_pose[4]]
        obj_pose[1] = [keypoint_pose[1], keypoint_pose[4]]
        obj_pose[2] = [current_gripper_pose, keypoint_pose[4]]
        obj_pose[3] = [current_gripper_pose, keypoint_pose[4]]
        obj_pose[4] = [current_gripper_pose, keypoint_pose[4]]
    elif task == 'put_money_in_safe':
        obj_pose[0] = [keypoint_pose[1], keypoint_pose[4]]
        obj_pose[1] = [keypoint_pose[1], keypoint_pose[4]]
        obj_pose[2] = [current_gripper_pose, keypoint_pose[4]]
        obj_pose[3] = [current_gripper_pose, keypoint_pose[4]]
        obj_pose[4] = [current_gripper_pose, keypoint_pose[4]]
    elif task == 'slide_block_to_color_target':
        bias = torch.tensor([[0.06, 0.06, 0, 0, 0, 0, 0]]).to(keypoint_pose[0].device)
        push_direction = keypoint_pose[1] - keypoint_pose[0]
        bias = push_direction / torch.norm(push_direction) * bias
        if num_keypoints == 2:
            obj_pose[0] = [keypoint_pose[0]+bias, keypoint_pose[1]]
            obj_pose[1] = [keypoint_pose[0]+bias, keypoint_pose[1]]
        elif num_keypoints == 5:
            obj_pose[0] = [keypoint_pose[0]+bias, keypoint_pose[4]]
            obj_pose[1] = [keypoint_pose[0]+bias, keypoint_pose[4]]
            obj_pose[2] = [keypoint_pose[1]+bias/2, keypoint_pose[4]]
            obj_pose[3] = [keypoint_pose[1]+bias/2, keypoint_pose[4]]
            obj_pose[4] = [keypoint_pose[1]+bias/2, keypoint_pose[4]]
    elif task == 'reach_and_drag':
        obj_pose[0] = [keypoint_pose[1]]
        obj_pose[1] = [keypoint_pose[1]]
        obj_pose[2] = [current_gripper_pose]
        obj_pose[3] = [current_gripper_pose]
        obj_pose[4] = [current_gripper_pose]
        obj_pose[5] = [current_gripper_pose]
    elif task == 'close_jar':
        bias = torch.tensor([[0.0, 0.0, 0.06, 0, 0, 0, 0]]).to(keypoint_pose[0].device)
        obj_pose[0] = [keypoint_pose[1], keypoint_pose[4]-bias]
        obj_pose[1] = [keypoint_pose[1], keypoint_pose[4]-bias]
        obj_pose[2] = [current_gripper_pose, keypoint_pose[4]-bias]
        obj_pose[3] = [current_gripper_pose, keypoint_pose[4]-bias]
        obj_pose[4] = [current_gripper_pose, keypoint_pose[4]-bias]
        obj_pose[5] = [current_gripper_pose, keypoint_pose[4]-bias]
    elif task == 'light_bulb_in':
        bias = torch.tensor([[0.0, 0.0, 0.06, 0, 0, 0, 0]]).to(keypoint_pose[0].device)
        obj_pose[0] = [keypoint_pose[1], keypoint_pose[5]-bias]
        obj_pose[1] = [keypoint_pose[1], keypoint_pose[5]-bias]
        obj_pose[2] = [current_gripper_pose, keypoint_pose[5]-bias]
        obj_pose[3] = [current_gripper_pose, keypoint_pose[5]-bias]
        obj_pose[4] = [current_gripper_pose, keypoint_pose[5]-bias]
        obj_pose[5] = [current_gripper_pose, keypoint_pose[5]-bias]
        obj_pose[6] = [keypoint_pose[5], keypoint_pose[5]-bias]
    return obj_pose[keypoint_step]

def object_name(task, lang_goal):
    if task == 'stack_cups':
        colors = [lang_goal.split()[2], lang_goal.split()[6], lang_goal.split()[-2]]
        obj_name = [f'{colors[0]} cup', f'{colors[1]} cup', f'{colors[2]} cup']
    elif task == 'place_cups':
        if lang_goal.split()[1] == '1':
            obj_name = ['cup 1', 'holder 1']
        elif lang_goal.split()[1] == '2':
            obj_name = ['cup 1', 'cup 2', 'holder 1', 'holder 2']
        elif lang_goal.split()[1] == '3':
            obj_name = ['cup 1', 'cup 2', 'cup 3', 'holder 1', 'holder 2', 'holder 3']
    elif task == 'push_button':
        color = lang_goal.split()[2]
        obj_name = [f'{color} button']
    elif task == 'close_fridge':
        obj_name = ['fridge handle']
    elif task == 'close_laptop_lid':
        obj_name = ['laptop lid']
    elif task == 'close_microwave':
        obj_name = ['microwave handle']
    elif task == 'open_door':
        obj_name = ['door handle']
    elif task == 'open_box':
        obj_name = ['box lid']
    elif task == 'open_drawer':
        option = lang_goal.split()[-2]
        obj_name = [f'{option} drawer handle']
    elif task == 'pick_and_lift':
        color = lang_goal.split()[3]
        obj_name = [f'{color} block', 'target position']
    elif task == 'pick_up_cup':
        color = lang_goal.split()[3]
        obj_name = [f'{color} cup']
    elif task == 'stack_blocks':
        color = lang_goal.split()[-2]
        if lang_goal.split()[1] == "2":
            obj_name = [f'{color} block 1', f'{color} block 2', 'target position']
        elif lang_goal.split()[1] == "3":
            obj_name = [f'{color} block 1', f'{color} block 2', f'{color} block 3', 'target position']
        elif lang_goal.split()[1] == "4":
            obj_name = [f'{color} block 1', f'{color} block 2', f'{color} block 4', f'{color} block 4', 'target position']
    elif task == 'put_groceries_in_cupboard':
        match = re.search(r'the (.*?) in', lang_goal)
        item = match.group(1)
        obj_name = [item, 'cupboard']
    elif task == 'put_money_in_safe':
        location = lang_goal.split()[-2]
        obj_name = ['money', f'{location} shelf']
    elif task == 'slide_block_to_color_target':
        color = lang_goal.split()[-2]
        obj_name = [f'{color} block', 'target']
    elif task == 'reach_and_drag':
        # TODO: get the position of block and target
        color = lang_goal.split()[-2]
        obj_name = ['stick']
    elif task == 'close_jar':
        color = lang_goal.split()[-2]
        obj_name = ['jar cover', f'{color} jar']
    elif task == 'light_bulb_in':
        color = lang_goal.split()[-3]
        obj_name = [f'{color} light bulb', 'bulb bracket']
    return obj_name

