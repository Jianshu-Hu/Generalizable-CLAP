import os
import copy
import config
import json
from string import Template
import random
import re
import torch
# from rlbench.tasks.put_all_groceries_in_cupboard import GROCERY_NAMES
# from rlbench.tasks.put_groceries_in_cupboard import GROCERY_NAMES
GROCERY_NAMES_in_put_all_groceries_in_cupboard = [
    'crackers',
    'chocolate jello',
    'strawberry jello',
    'soup',
    'spam',
    'mustard',
    'sugar',
]
GROCERY_NAMES_in_put_groceries_in_cupboard = [
    'crackers',
    'chocolate jello',
    'strawberry jello',
    'soup',
    'tuna',
    'spam',
    'coffee',
    'mustard',
    'sugar',
]

SHAPE_NAMES = ['cube', 'cylinder', 'triangular prism', 'star', 'moon']

PIECES = ['king', 'kingside_bishop', 'kingside_rook', 'kingside_knight', 'pawn_a',
          'pawn_b', 'pawn_c', 'pawn_d', 'pawn_e', 'pawn_f', 'pawn_g', 'pawn_h',
          'queen', 'queenside_bishop', 'queenside_knight', 'queenside_rook']

COLORS = [
    ('red', (1.0, 0.0, 0.0)),
    ('maroon', (0.5, 0.0, 0.0)),
    ('lime', (0.0, 1.0, 0.0)),
    ('green', (0.0, 0.5, 0.0)),
    ('blue', (0.0, 0.0, 1.0)),
    ('navy', (0.0, 0.0, 0.5)),
    ('yellow', (1.0, 1.0, 0.0)),
    ('cyan', (0.0, 1.0, 1.0)),
    ('magenta', (1.0, 0.0, 1.0)),
    ('silver', (0.75, 0.75, 0.75)),
    ('gray', (0.5, 0.5, 0.5)),
    ('orange', (1.0, 0.5, 0.0)),
    ('olive', (0.5, 0.5, 0.0)),
    ('purple', (0.5, 0.0, 0.5)),
    ('teal', (0, 0.5, 0.5)),
    ('azure', (0.0, 0.5, 1.0)),
    ('violet', (0.5, 0.0, 1.0)),
    ('rose', (1.0, 0.0, 0.5)),
    ('black', (0.0, 0.0, 0.0)),
    ('white', (1.0, 1.0, 1.0)),
]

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

# for task tower4, extract the ordered colors from the language goal.
def detect_ordered_colors(text):
    # List of (regex pattern, template, placeholder positions)
    patterns = [
        (r"stack the (\w+) block on top of it", "stack the {color} block on top of it", [1]),
        (r"place the (\w+) block on top of the (\w+) one", "place the {color} block on top of the {prev} one",
         [1]),
        (r"stack the (\w+) block", "stack the {color} block", [1]),
        (r"first place the (\w+) block", "first place the {color} block", [1]),
        (r"pick up and set down the (\w+) block", "pick up and set down the {color} block", [1]),
        (r"add the (\w+) cube", "add the {color} cube", [1])
    ]

    colors = []
    i = 0  # Current search position in the string
    n = len(text)

    while i < n:
        for pattern, template, var_indices in patterns:
            regex = re.compile(pattern, re.IGNORECASE)
            match = regex.match(text, pos=i)  # Match starting at position i
            if match:
                # Extract all placeholders (e.g., color, prev)
                for idx in var_indices:
                    colors.append(match.group(idx))  # Add captured color/prev
                i = match.end()  # Move to the end of the match
                break  # Move to next character after this match
        else:
            i += 1  # If no match, advance by 1 character

    return colors

# decompose the high-level language goal into low-level step language instruction.
def low_level_instruction(lang_goal, task_name, lang_level, num_episodes_keypoints=0, lang_aug=True):
    data_name = f'utils/language_plan/level_{lang_level}_step_instructions.jsonl'
    combined_dict = {}
    with open(data_name, "r") as f:
        for line in f:
            entry = json.loads(line)
            combined_dict.update(entry)

    low_level_instructions = []
    if task_name in {'basketball_in_hoop', 'close_box', 'empty_dishwasher', 'slide_block_to_target',
                     'turn_oven_on', 'close_laptop_lid', 'scoop_with_spatula', 'get_ice_from_fridge',
                     'straighten_rope', 'move_hanger', 'hockey', 'wipe_desk', 'close_fridge', 'close_microwave',
                     'open_door', 'open_box', 'lamp_on', 'close_fridge2', 'close_laptop_lid2', 'close_microwave2',
                     'open_door2', 'open_box2', 'close_door', 'toilet_seat_up', 'take_shoes_out_of_box', 'open_fridge',
                     'open_laptop_lid', 'open_microwave', 'close_grill'}:
        # no variation
        for step in range(len(combined_dict[task_name])):
            all_step_variations = combined_dict[task_name][step]
            if lang_aug:
                low_level_instructions.append(random.choice(all_step_variations))
            else:
                low_level_instructions.append(all_step_variations[0])
    elif task_name == 'stack_cups':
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
    elif task_name in {'insert_onto_square_peg', 'reach_and_drag', 'close_jar'}:
        color = lang_goal.split()[-2]
        for step in range(len(combined_dict[task_name])):
            all_step_variations = combined_dict[task_name][step]
            if lang_aug:
                low_level_instructions.append(
                    Template(random.choice(all_step_variations)).safe_substitute(color=color))
            else:
                low_level_instructions.append(
                    Template(all_step_variations[0]).safe_substitute(color=color))
    elif task_name in {'open_drawer', 'put_item_in_drawer', 'open_drawer_long', 'open_drawer2', 'open_drawer3',
                       'close_drawer'}:
        option = lang_goal.split()[-2]
        for step in range(len(combined_dict[task_name])):
            all_step_variations = combined_dict[task_name][step]
            if lang_aug:
                low_level_instructions.append(
                    Template(random.choice(all_step_variations)).safe_substitute(option=option))
            else:
                low_level_instructions.append(
                    Template(all_step_variations[0]).safe_substitute(option=option))
    elif task_name == 'put_items_in_drawer':
        option = lang_goal.split()[5]
        items = [lang_goal.split()[2], lang_goal.split()[9], lang_goal.split()[13][:-1]]
        for step in range(len(combined_dict[task_name])):
            all_step_variations = combined_dict[task_name][step]
            if lang_aug:
                low_level_instructions.append(
                    Template(random.choice(all_step_variations)).safe_substitute(option=option,
                                                                    item1=items[0], item2=items[1], item3=items[2]))
            else:
                low_level_instructions.append(
                    Template(all_step_variations[0]).safe_substitute(option=option,
                                                                     item1=items[0], item2=items[1], item3=items[2]))
    elif task_name == 'put_all_groceries_in_cupboard':
        for item in GROCERY_NAMES_in_put_all_groceries_in_cupboard:
            for step in range(len(combined_dict['put_groceries_in_cupboard'])):
                all_step_variations = combined_dict['put_groceries_in_cupboard'][step]
                if lang_aug:
                    low_level_instructions.append(
                        Template(random.choice(all_step_variations)).safe_substitute(item=item))
                else:
                    low_level_instructions.append(
                        Template(all_step_variations[0]).safe_substitute(item=item))
    elif task_name in {'meat_on_grill', 'meat_off_grill'}:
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
    elif task_name in {'put_money_in_safe', 'put_cube_in_safe'}:
        location = lang_goal.split()[-2]
        for step in range(len(combined_dict[task_name])):
            all_step_variations = combined_dict[task_name][step]
            if lang_aug:
                low_level_instructions.append(
                    Template(random.choice(all_step_variations)).safe_substitute(location=location))
            else:
                low_level_instructions.append(
                    Template(all_step_variations[0]).safe_substitute(location=location))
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
    elif task_name == 'push_buttons4':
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
        elif len(lang_goal.split()) == 19:
            task_name_tmp = 'push_buttons_4'
            colors0 = lang_goal.split()[2]
            colors1 = lang_goal.split()[7]
            colors2 = lang_goal.split()[12]
            colors3 = lang_goal.split()[17]
            for step in range(len(combined_dict[task_name_tmp])):
                all_step_variations = combined_dict[task_name_tmp][step]
                if lang_aug:
                    low_level_instructions.append(
                        Template(random.choice(all_step_variations)).safe_substitute(colors0=colors0, colors1=colors1,
                                                                               colors2=colors2, colors3=colors3))
                else:
                    low_level_instructions.append(
                        Template(all_step_variations[0]).safe_substitute(colors0=colors0, colors1=colors1,
                                                                               colors2=colors2, colors3=colors3))
    elif task_name in {'put_groceries_in_cupboard', 'place_shape_in_shape_sorter'}:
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
    elif task_name in {'pick_and_lift', 'pick_and_lift_cylinder', 'pick_and_lift_moon',
                       'pick_and_lift_star', 'pick_and_lift_toy', 'pick_up_cup'}:
        color = lang_goal.split()[3]
        for step in range(len(combined_dict[task_name])):
            all_step_variations = combined_dict[task_name][step]
            if lang_aug:
                low_level_instructions.append(
                    Template(random.choice(all_step_variations)).safe_substitute(color=color))
            else:
                low_level_instructions.append(
                    Template(all_step_variations[0]).safe_substitute(color=color))
    elif task_name == 'stack_blocks':
        color = [lang_goal.split()[-2]]
        if lang_goal.split()[1] == "2":
            task_name_tmp = 'stack_blocks_2'
            colors = color * 2
        elif lang_goal.split()[1] == "3":
            task_name_tmp = 'stack_blocks_3'
            colors = color * 3
        elif lang_goal.split()[1] == "4":
            task_name_tmp = 'stack_blocks_4'
            colors = color * 4
        substitutions = {f'colors{i}': color for i, color in enumerate(colors)}
        for step in range(len(combined_dict[task_name_tmp])):
            all_step_variations = combined_dict[task_name_tmp][step]
            if lang_aug:
                low_level_instructions.append(
                    Template(random.choice(all_step_variations)).safe_substitute(**substitutions))
            else:
                low_level_instructions.append(
                    Template(all_step_variations[0]).safe_substitute(**substitutions))
    elif task_name == 'tower4':
        colors = detect_ordered_colors(lang_goal)
        substitutions = {f'colors{i}': color for i, color in enumerate(colors)}
        if len(colors) == 1:
            task_name_tmp = 'stack_blocks_1'
        elif len(colors) == 2:
            task_name_tmp = 'stack_blocks_2'
        elif len(colors) == 3:
            task_name_tmp = 'stack_blocks_3'
        elif len(colors) == 4:
            task_name_tmp = 'stack_blocks_4'
        for step in range(len(combined_dict[task_name_tmp])):
            all_step_variations = combined_dict[task_name_tmp][step]
            if lang_aug:
                low_level_instructions.append(
                    Template(random.choice(all_step_variations)).safe_substitute(**substitutions))
            else:
                low_level_instructions.append(
                    Template(all_step_variations[0]).safe_substitute(**substitutions))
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
    elif task_name == 'sweep_to_dustpan_of_size':
        size = lang_goal.split()[-2]
        if num_episodes_keypoints == 4:
            task_name_tmp = 'sweep_to_dustpan_of_size_1'
        elif num_episodes_keypoints == 5:
            task_name_tmp = 'sweep_to_dustpan_of_size_2'
        else:
            task_name_tmp = 'sweep_to_dustpan_of_size_1'
        for step in range(len(combined_dict[task_name_tmp])):
            all_step_variations = combined_dict[task_name_tmp][step]
            if lang_aug:
                low_level_instructions.append(
                    Template(random.choice(all_step_variations)).safe_substitute(size=size))
            else:
                low_level_instructions.append(
                    Template(all_step_variations[0]).safe_substitute(size=size))
    else:
        raise ValueError('not implemented')

    return low_level_instructions

def keypoint_data(args, lang_goal, whole_step_lang_instructions=None,
                  last_step_lang_goal=None, step_lang_goal=None,
                  current_step_idx=None, wpt_img_numpy=None, current_wpt_img_numpy=None, current_grip_open=None,
                  obj_img_numpy=None, obj_color=None, different_view_path=None, img_bytes_list=None, inference=False):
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
                obj_name = object_name(args.task_name, obj_color)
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
                # for creating training data, we need to provide the answer
                open = 'open' if current_grip_open == 1 else 'close'
                content = f"<think> The gripper is currently at keypoints"\
                          f" {current_wpt_img_numpy[0]}, {current_wpt_img_numpy[1]}, {current_wpt_img_numpy[2]} and"\
                          f" it is {open}."
                obj_name = object_name(args.task_name, obj_color)
                for obj_idx in range(len(obj_name)):
                    content += f" The {obj_name[obj_idx]} is currently at keypoints {obj_img_numpy[obj_idx][0]}, {obj_img_numpy[obj_idx][1]}, {obj_img_numpy[obj_idx][2]}."
                content += ' </think>\n'
                content += f"<answer> The next step is {step_lang_goal} And the keypoints for next step are {wpt_img_numpy[0]}, {wpt_img_numpy[1]}, {wpt_img_numpy[2]} </answer>"
                new_sample['messages'].append({"role": "assistant", "content": content})
        elif args.cot == 3:
            # add the all sub-step instructions as the task plan to the thinking process.
            new_sample = {"messages": [{"role": "user",
                                        "content": f"<image><image><image> Here are the different views of"
                                                   f" the scene where a robot arm {lang_goal}."
                                                   f" What is the next step and "
                                                   f"what are the keypoints in each view?"
                                                   " Output the thinking process in <think> </think> and final answer"
                                                   " in <answer> </answer> tags."
                                        }],
                          "images": images}
            if not inference:
                # for creating training data, we need to provide the answer
                content = "<think> "
                content += whole_step_lang_instructions
                content += " </think>\n"
                content += f"<answer> The next step is {step_lang_goal} And the keypoints for next step are {wpt_img_numpy[0]}, {wpt_img_numpy[1]}, {wpt_img_numpy[2]} </answer>"
                new_sample['messages'].append({"role": "assistant",
                    "content": content})
        elif args.cot == 4:
            # add the all sub-step instructions in the input.
            content = f"<image><image><image> Here are the different views of the scene where a robot arm {lang_goal}."
            content += " " + whole_step_lang_instructions
            content += f" What is the next step and what are the keypoints in each view?"
            new_sample = {"messages": [{"role": "user",
                                        "content": content}],
                          "images": images}
            if not inference:
                # for creating training data, we need to provide the answer
                content = f" The next step is {step_lang_goal} And the keypoints for"\
                          f" next step are {wpt_img_numpy[0]}, {wpt_img_numpy[1]}, {wpt_img_numpy[2]}"
                new_sample['messages'].append({"role": "assistant",
                    "content": content})
        elif args.cot == 5:
            # add the gripper and object position to help reasoning.
            if last_step_lang_goal is None:
                content = f"<image><image><image> Here are the different views of the scene where a robot arm {lang_goal}."
                content += " " + whole_step_lang_instructions
                content += f" What is the next step and what are the keypoints in each view?" \
                           f" Output the thinking process in <think> </think> and final answer" \
                           f" in <answer> </answer> tags."
                new_sample = {"messages": [{"role": "user",
                                            "content": content}],
                              "images": images}
                if not inference:
                    # for creating training data, we need to provide the answer
                    open = "open" if current_grip_open == 1 else "close"
                    content = f"<think> The robot arm is at the initial position and it is {open}."
                    obj_name = object_name(args.task_name, obj_color)
                    for obj_idx in range(len(obj_name)):
                        content += f" The {obj_name[obj_idx]} is currently at keypoints {obj_img_numpy[obj_idx][0]}, {obj_img_numpy[obj_idx][1]}, {obj_img_numpy[obj_idx][2]}."
                    content += f" </think>\n"
                    content += f"<answer> The next step is {step_lang_goal} And the keypoints for next step are {wpt_img_numpy[0]}, {wpt_img_numpy[1]}, {wpt_img_numpy[2]} </answer>"
                    new_sample['messages'].append({"role": "assistant",
                                                   "content": content})
            else:
                content = f"<image><image><image> Here are the different views of the scene where a robot arm {lang_goal}."
                content += " " + whole_step_lang_instructions
                content += f" What is the next step and what are the keypoints in each view?" \
                           f" Output the thinking process in <think> </think> and final answer" \
                           f" in <answer> </answer> tags."
                new_sample = {"messages": [{"role": "user",
                                            "content": content}],
                              "images": images}
                if not inference:
                    # for creating training data, we need to provide the answer
                    open = "open" if current_grip_open == 1 else "close"
                    content = f"<think>  The gripper is currently at keypoints" \
                              f" {current_wpt_img_numpy[0]}, {current_wpt_img_numpy[1]}, {current_wpt_img_numpy[2]} and" \
                              f" it is {open}."
                    obj_name = object_name(args.task_name, obj_color)
                    for obj_idx in range(len(obj_name)):
                        content += f" The {obj_name[obj_idx]} is currently at keypoints {obj_img_numpy[obj_idx][0]}, {obj_img_numpy[obj_idx][1]}, {obj_img_numpy[obj_idx][2]}."
                    content += f" </think>\n"
                    content += f"<answer> The next step is {step_lang_goal} And the keypoints for next step are {wpt_img_numpy[0]}, {wpt_img_numpy[1]}, {wpt_img_numpy[2]} </answer>"
                    new_sample['messages'].append({"role": "assistant",
                                                   "content": content})
        elif args.cot == 6:
            # add the last step instruction in the input.
            if last_step_lang_goal is None:
                content = f"<image><image><image> Here are the different views of the scene where a robot arm {lang_goal}."
                content += " " + whole_step_lang_instructions
                content += f" Currently, the robot arm is at the initial position."
                content += f" What is the next step and what are the keypoints in each view?" \
                           f" Output the thinking process in <think> </think> and final answer" \
                           f" in <answer> </answer> tags."
                new_sample = {"messages": [{"role": "user",
                                            "content": content}],
                              "images": images}
                if not inference:
                    # for creating training data, we need to provide the answer
                    open = 'open' if current_grip_open == 1 else 'close'
                    content = f'<think> The robot arm is at the initial position and it is {open}.'
                    obj_name = object_name(args.task_name, obj_color)
                    for obj_idx in range(len(obj_name)):
                        content += f" The {obj_name[obj_idx]} is currently at keypoints {obj_img_numpy[obj_idx][0]}, {obj_img_numpy[obj_idx][1]}, {obj_img_numpy[obj_idx][2]}."
                    content += " </think>\n"
                    content += f"<answer> The next step is {step_lang_goal} And the keypoints for next step are {wpt_img_numpy[0]}, {wpt_img_numpy[1]}, {wpt_img_numpy[2]} </answer>"
                    new_sample['messages'].append({"role": "assistant",
                                                   "content": content})
            else:
                content = f"<image><image><image> Here are the different views of the scene where a robot arm {lang_goal}."
                content += " " + whole_step_lang_instructions
                content += f" The last executed step instruction is {last_step_lang_goal}"
                content += f" What is the next step and what are the keypoints in each view?" \
                           f" Output the thinking process in <think> </think> and final answer" \
                           f" in <answer> </answer> tags."
                new_sample = {"messages": [{"role": "user",
                                            "content": content}],
                              "images": images}
                if not inference:
                    # for creating training data, we need to provide the answer
                    open = 'open' if current_grip_open == 1 else 'close'
                    content = f"<think>  The gripper is currently at keypoints" \
                              f" {current_wpt_img_numpy[0]}, {current_wpt_img_numpy[1]}, {current_wpt_img_numpy[2]} and" \
                              f" it is {open}."
                    obj_name = object_name(args.task_name, obj_color)
                    for obj_idx in range(len(obj_name)):
                        content += f" The {obj_name[obj_idx]} is currently at keypoints {obj_img_numpy[obj_idx][0]}, {obj_img_numpy[obj_idx][1]}, {obj_img_numpy[obj_idx][2]}."
                    content += f" </think>\n"
                    content += f"<answer> The next step is {step_lang_goal} And the keypoints for next step are {wpt_img_numpy[0]}, {wpt_img_numpy[1]}, {wpt_img_numpy[2]} </answer>"
                    new_sample['messages'].append({"role": "assistant",
                                                   "content": content})
        elif args.cot == 7:
            # add the solution for GRPO
            if last_step_lang_goal is None:
                content = f"<image><image><image> Here are the different views of the scene where a robot arm {lang_goal}."
                content += " " + whole_step_lang_instructions
                content += f" Currently, the robot arm is at the initial position."
                content += f" What is the next step and what are the keypoints in each view?" \
                           f" Output the thinking process in <think> </think> and final answer" \
                           f" in <answer> </answer> tags."
                new_sample = {"messages": [{"role": "user",
                                            "content": content}],
                              "images": images}
                if not inference:
                    new_sample['solution'] = (
                        f"<answer> The next step is {step_lang_goal} And the keypoints for next step are"
                        f" {wpt_img_numpy[0]}, {wpt_img_numpy[1]}, {wpt_img_numpy[2]}. </answer>")
            else:
                content = f"<image><image><image> Here are the different views of the scene where a robot arm {lang_goal}."
                content += " " + whole_step_lang_instructions
                content += f" The last executed step instruction is {last_step_lang_goal}"
                content += f" What is the next step and what are the keypoints in each view?" \
                           f" Output the thinking process in <think> </think> and final answer" \
                           f" in <answer> </answer> tags."
                new_sample = {"messages": [{"role": "user",
                                            "content": content}],
                              "images": images}
                if not inference:
                    new_sample['solution'] = (
                        f"<answer> The next step is {step_lang_goal} And the keypoints for next step are"
                        f" {wpt_img_numpy[0]}, {wpt_img_numpy[1]}, {wpt_img_numpy[2]}. </answer>")
        elif args.cot == 8:
            # objects position prediction
            content = f"<image><image><image> Here are the different views of the scene where a robot arm {lang_goal}."
            content += f" Where are the gripper and the objects in each view?"
            new_sample = {"messages": [{"role": "user",
                                        "content": content}],
                          "images": images}
            if not inference:
                # for creating training data, we need to provide the answer
                open = 'open' if current_grip_open == 1 else 'close'
                if last_step_lang_goal is None:
                    content = f'The gripper is at the initial position and it is {open}.'
                else:
                    content = f"The gripper is currently at keypoints" \
                              f" {current_wpt_img_numpy[0]}, {current_wpt_img_numpy[1]}, {current_wpt_img_numpy[2]} and" \
                              f" it is {open}."
                obj_name = object_name(args.task_name, obj_color)
                for obj_idx in range(len(obj_name)):
                    content += (f" The {obj_name[obj_idx]} is currently at keypoints"
                                f" {obj_img_numpy[obj_idx][0]}, {obj_img_numpy[obj_idx][1]}, {obj_img_numpy[obj_idx][2]}.")
                new_sample['messages'].append({"role": "assistant",
                                               "content": content})
        elif args.cot == 9:
            # only predict task-related objects.
            if last_step_lang_goal is None:
                content = f"<image><image><image> Here are the different views of the scene where a robot arm {lang_goal}."
                content += " " + whole_step_lang_instructions
                content += f" Currently, the robot arm is at the initial position."
                content += f" What is the next step and what are the keypoints in each view?" \
                           f" Output the thinking process in <think> </think> and final answer" \
                           f" in <answer> </answer> tags."
                new_sample = {"messages": [{"role": "user",
                                            "content": content}],
                              "images": images}
                if not inference:
                    # for creating training data, we need to provide the answer
                    open = 'open' if current_grip_open == 1 else 'close'
                    content = f'<think> The gripper is at the initial position and it is {open}.'
                    obj_name = object_name(args.task_name, obj_color)
                    for obj_idx in range(len(obj_name)):
                        if obj_name[obj_idx] in whole_step_lang_instructions:
                            content += f" The {obj_name[obj_idx]} is currently at keypoints {obj_img_numpy[obj_idx][0]}, {obj_img_numpy[obj_idx][1]}, {obj_img_numpy[obj_idx][2]}."
                    content += " </think>\n"
                    content += f"<answer> The next step is {step_lang_goal} And the keypoints for next step are {wpt_img_numpy[0]}, {wpt_img_numpy[1]}, {wpt_img_numpy[2]} </answer>"
                    new_sample['messages'].append({"role": "assistant",
                                                   "content": content})
            else:
                content = f"<image><image><image> Here are the different views of the scene where a robot arm {lang_goal}."
                content += " " + whole_step_lang_instructions
                content += f" The last executed step instruction is {last_step_lang_goal}"
                content += f" What is the next step and what are the keypoints in each view?" \
                           f" Output the thinking process in <think> </think> and final answer" \
                           f" in <answer> </answer> tags."
                new_sample = {"messages": [{"role": "user",
                                            "content": content}],
                              "images": images}
                if not inference:
                    # for creating training data, we need to provide the answer
                    open = 'open' if current_grip_open == 1 else 'close'
                    content = f"<think>  The gripper is currently at keypoints" \
                              f" {current_wpt_img_numpy[0]}, {current_wpt_img_numpy[1]}, {current_wpt_img_numpy[2]} and" \
                              f" it is {open}."
                    obj_name = object_name(args.task_name, obj_color)
                    for obj_idx in range(len(obj_name)):
                        if obj_name[obj_idx] in whole_step_lang_instructions:
                            content += f" The {obj_name[obj_idx]} is currently at keypoints {obj_img_numpy[obj_idx][0]}, {obj_img_numpy[obj_idx][1]}, {obj_img_numpy[obj_idx][2]}."
                    content += f" </think>\n"
                    content += f"<answer> The next step is {step_lang_goal} And the keypoints for next step are {wpt_img_numpy[0]}, {wpt_img_numpy[1]}, {wpt_img_numpy[2]} </answer>"
                    new_sample['messages'].append({"role": "assistant",
                                                   "content": content})
        elif args.cot == 10:
            # with whole steps and last step instruction, reason about current subtask goal, subtask plan and task-related objects.
            content = f"<image><image><image> Here are the different views of the scene where a robot arm {lang_goal}."
            content += " " + whole_step_lang_instructions
            if last_step_lang_goal is None:
                content += f" Currently, the robot arm is at the initial position."
            else:
                content += f" The last executed step instruction is {last_step_lang_goal}"
            content += f" What is the next step and what are the keypoints in each view?" \
                       f" Output the thinking process in <think> </think> and final answer" \
                       f" in <answer> </answer> tags."
            new_sample = {"messages": [{"role": "user",
                                        "content": content}],
                          "images": images}
            if not inference:
                # for creating training data, we need to provide the answer
                content = '<think>'
                content += f" According to the language plan, the next step is {step_lang_goal}"

                obj_name = object_name(args.task_name, obj_color)
                content += " The objects related to next step are gripper"
                for obj_idx in range(len(obj_name)):
                    if obj_name[obj_idx] in whole_step_lang_instructions:
                        content += f", {obj_name[obj_idx]}"
                content += '. '

                open = 'open' if current_grip_open == 1 else 'close'
                if last_step_lang_goal is None:
                    content += f'The gripper is at the initial position and it is {open}.'
                else:
                    content += f"The gripper is currently at keypoints" \
                              f" {current_wpt_img_numpy[0]}, {current_wpt_img_numpy[1]}, {current_wpt_img_numpy[2]} and" \
                              f" it is {open}."
                for obj_idx in range(len(obj_name)):
                    if obj_name[obj_idx] in whole_step_lang_instructions:
                        content += f" The {obj_name[obj_idx]} is currently at keypoints {obj_img_numpy[obj_idx][0]}, {obj_img_numpy[obj_idx][1]}, {obj_img_numpy[obj_idx][2]}."
                content += " </think>\n"
                content += f"<answer> The next step is {step_lang_goal} And the keypoints for next step are {wpt_img_numpy[0]}, {wpt_img_numpy[1]}, {wpt_img_numpy[2]} </answer>"
                new_sample['messages'].append({"role": "assistant",
                                               "content": content})
        elif args.cot == 11:
            # directly output the step instruction and keypoints.
            content = f"<image><image><image> Here are the different views of the scene where a robot arm {lang_goal}."
            content += " " + whole_step_lang_instructions
            if last_step_lang_goal is None:
                content += f" Currently, the robot arm is at the initial position."
            else:
                content += f" The last executed step instruction is {last_step_lang_goal}"
            content += f" What is the next step and what are the keypoints in each view?"
            new_sample = {"messages": [{"role": "user",
                                        "content": content}],
                          "images": images}
            if not inference:
                content = f"The next step is {step_lang_goal} And the keypoints for next step are {wpt_img_numpy[0]}, {wpt_img_numpy[1]}, {wpt_img_numpy[2]}"
                new_sample['messages'].append({"role": "assistant",
                                               "content": content})
    return new_sample

def task_decomposition(task_name, lang_goal, current_step_idx, lang_instructions):
    """
    Decompose the task into sub-tasks and return the sub-task goal and plan.
    """
    long_horizon_tasks = {'put_item_in_drawer', 'push_buttons', 'stack_blocks', 'place_cups', 'stack_cups',
                          'empty_dishwasher', 'setup_chess',
                          'push_buttons4', 'take_shoes_out_of_box', 'put_items_in_drawer', 'tower4', 'put_all_groceries_in_cupboard'}
    if task_name in long_horizon_tasks:
        if task_name == 'put_item_in_drawer':
            option = lang_goal.split()[-2]
            sub_task_idx = [0, 3, 10]
            sub_task_goal = [f'open the {option} drawer',
                             f'put the item in the {option} drawer']
        elif task_name in {'push_buttons', 'push_buttons4'}:
            if len(lang_goal.split()) == 4:
                colors0 = lang_goal.split()[2]
                sub_task_idx = [0, 2]
                sub_task_goal = [f'push the {colors0} button']
            elif len(lang_goal.split()) == 9:
                colors0 = lang_goal.split()[2]
                colors1 = lang_goal.split()[7]
                sub_task_idx = [0, 2, 4]
                sub_task_goal = [f'push the {colors0} button',
                                 f'push the {colors1} button']
            elif len(lang_goal.split()) == 14:
                colors0 = lang_goal.split()[2]
                colors1 = lang_goal.split()[7]
                colors2 = lang_goal.split()[12]
                sub_task_idx = [0, 2, 4, 6]
                sub_task_goal = [f'push the {colors0} button',
                                 f'push the {colors1} button',
                                 f'push the {colors2} button']
            elif len(lang_goal.split()) == 19:
                colors0 = lang_goal.split()[2]
                colors1 = lang_goal.split()[7]
                colors2 = lang_goal.split()[12]
                colors3 = lang_goal.split()[17]
                sub_task_idx = [0, 2, 4, 6, 8]
                sub_task_goal = [f'push the {colors0} button',
                                 f'push the {colors1} button',
                                 f'push the {colors2} button',
                                 f'push the {colors3} button']
        elif task_name == 'stack_blocks':
            colors = [lang_goal.split()[-2]] * 4
            sub_task_idx = [0, 5, 11, 17, 23]
            sub_task_goal = [f'stack the first {colors[0]} block on the target',
                             f'stack the second {colors[1]} block on the first {colors[0]} block',
                             f'stack the third {colors[2]} block on the second {colors[1]} block',
                             f'stack the forth {colors[3]} block on the third {colors[2]} block',]
        elif task_name == 'place_cups':
            sub_task_idx = [0, 6, 12, 18]
            sub_task_goal = ['place the cup 1 on the cup holder 1',
                             'place the cup 2 on the cup holder 2',
                             'place the cup 3 on the cup holder 3']
        elif task_name == 'stack_cups':
            colors = [lang_goal.split()[2], lang_goal.split()[6], lang_goal.split()[-2]]
            sub_task_idx = [0, 5, 10]
            sub_task_goal = [f'place the {colors[0]} cup on the {colors[2]} cup',
                             f'place the {colors[1]} cup on the {colors[2]} cup',]
        elif task_name == 'empty_dishwasher':
            sub_task_idx = [0, 5, 8, 12]
            sub_task_goal = ['open the dishwasher door',
                             'pulls the rack out',
                             'take the plate out of the dishwasher',]
        elif task_name == 'setup_chess':
            sub_task_idx = [0, 5, 10, 15]
            sub_task_goal = ['setup the first chess piece',
                             'setup the second chess piece',
                             'setup the third chess piece',]
        elif task_name == 'take_shoes_out_of_box':
            sub_task_idx = [0, 3, 9, 14]
            sub_task_goal = ['open the box',
                             'take the first shoe out of the box',
                             'take the second shoe out of the box']
        elif task_name == 'put_items_in_drawer':
            option = lang_goal.split()[5]
            items = [lang_goal.split()[2], lang_goal.split()[9], lang_goal.split()[13][:-1]]
            sub_task_idx = [0, 3, 10, 16, 22]
            sub_task_goal = [f'open the {option} drawer',
                             f'put the {items[0]} in the {option} drawer',
                             f'put the {items[1]} in the {option} drawer',
                             f'put the {items[2]} in the {option} drawer']
        elif task_name == 'tower4':
            colors = detect_ordered_colors(lang_goal)
            sub_task_idx = [0, 5, 11, 17, 23]
            if len(colors) == 1:
                sub_task_goal = [f'stack the first {colors[0]} block on the target']
            elif len(colors) == 2:
                sub_task_goal = [f'stack the first {colors[0]} block on the target',
                                 f'stack the second {colors[1]} block on the first {colors[0]} block']
            elif len(colors) == 3:
                sub_task_goal = [f'stack the first {colors[0]} block on the target',
                                 f'stack the second {colors[1]} block on the first {colors[0]} block',
                                 f'stack the third {colors[2]} block on the second {colors[1]} block']
            elif len(colors) == 4:
                sub_task_goal = [f'stack the first {colors[0]} block on the target',
                                 f'stack the second {colors[1]} block on the first {colors[0]} block',
                                 f'stack the third {colors[2]} block on the second {colors[1]} block',
                                 f'stack the forth {colors[3]} block on the third {colors[2]} block']
        elif task_name == 'put_all_groceries_in_cupboard':
            sub_task_idx = [0]
            sub_task_goal = []
            for i, item in enumerate(GROCERY_NAMES_in_put_all_groceries_in_cupboard):
                sub_task_idx.append((i+1)*5)
                sub_task_goal.append(f'put the {item} in the cupboard')

        for i in range(1, len(sub_task_idx)):
            if current_step_idx < sub_task_idx[i]:
                break
        return sub_task_goal[i-1], lang_instructions[sub_task_idx[i-1]:sub_task_idx[i]]
    else:
        return lang_goal, lang_instructions

def lang_plan_data(task_name, lang_goal, step_lang_instructions, step_idx):
    if step_idx == 0:
        content = f"Currently, the robot arm is at the initial position."
    else:
        content = f"The last executed step instruction is {step_lang_instructions[step_idx - 1]}"
    content += f" What are the steps of a robot arm {lang_goal}?"
    new_sample = {"messages": [
        {"role": "user",
         "content": content}]
    }

    if task_name in {'slide_block_to_color_target', 'sweep_to_dustpan_of_size'}:
        if task_name == 'slide_block_to_color_target':
            step_lang_instructions_1 = low_level_instruction(lang_goal, task_name,
                                                           lang_level=1, lang_aug=False,
                                                           num_episodes_keypoints=2)
            step_lang_instructions_2 = low_level_instruction(lang_goal, task_name,
                                                           lang_level=1, lang_aug=False,
                                                           num_episodes_keypoints=5)
        elif task_name == 'sweep_to_dustpan_of_size':
            step_lang_instructions_1 = low_level_instruction(lang_goal, task_name,
                                                           lang_level=1, lang_aug=False,
                                                           num_episodes_keypoints=4)
            step_lang_instructions_2 = low_level_instruction(lang_goal, task_name,
                                                           lang_level=1, lang_aug=False,
                                                           num_episodes_keypoints=5)
        content = f"Here are the {len(step_lang_instructions_1)} steps to {lang_goal}: \n"
        for _ind, _lang_instruction in enumerate(step_lang_instructions_1):
            content += f"{_ind + 1}. {_lang_instruction}\n"
        content += f"Or the {len(step_lang_instructions_2)} steps to {lang_goal}:\n"
        for _ind, _lang_instruction in enumerate(step_lang_instructions_2):
            content += f"{_ind + 1}. {_lang_instruction}\n"
        new_sample['messages'].append({"role": "assistant",
                                       "content": content})
    else:
        sub_task_goal, sub_task_instructions = task_decomposition(task_name, lang_goal, step_idx, step_lang_instructions)
        content = f"Here are the {len(sub_task_instructions)} steps to {sub_task_goal}: \n"
        for _ind, _lang_instruction in enumerate(sub_task_instructions):
            content += f"{_ind + 1}. {_lang_instruction}\n"
        new_sample['messages'].append({"role": "assistant",
                                       "content": content})
    return new_sample

def extract_step_lang_keypoint(args, response):
    try:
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
            if args.cot in {1, 4, 11}:
                match = re.search(r"The next step is (.*?) And the keypoints", response, re.IGNORECASE)
                step_lang_goal = match.group(1).strip()
                keypoints = re.search(r"keypoints for next step are (\[.+\])", response).group(1)
                numbers = list(map(int, re.findall(r'\d+', keypoints)))
            else:
                answer = re.search(r'<answer>(.*?)</answer>', response).group(1)
                match = re.search(r"The next step is (.*?) And the keypoints", answer, re.IGNORECASE)
                step_lang_goal = match.group(1).strip()
                keypoints = re.search(r"keypoints for next step are (\[.+\])", answer).group(1)
                numbers = list(map(int, re.findall(r'\d+', keypoints)))
    except Exception as e:
        step_lang_goal = response
        numbers = [0]
    return step_lang_goal, numbers

TASK_RELATED_OBJECTS = {'stack_cups': ['cup1_visual', 'cup2_visual', 'cup3_visual'],
                        'push_button': ['push_button_target'],
                        'reach_and_drag': ['stick', 'cube', 'target0', 'distractor1', 'distractor2', 'distractor3'],
                        'close_fridge': ['door_top'],
                        'close_fridge2': ['door_top'],
                        'open_fridge': ['door_top'],
                        'close_laptop_lid': ['lid'],
                        'close_laptop_lid2': ['lid'],
                        'open_laptop_lid': ['lid'],
                        'close_microwave': ['microwave_door'],
                        'close_microwave2': ['microwave_door'],
                        'open_microwave': ['microwave_door'],
                        'close_grill': ['handle_visual'],
                        'open_door': ['open_door_handle'],
                        'open_door2': ['open_door_handle'],
                        'close_door': ['open_door_handle'],
                        'toilet_seat_up': ['toilet_seat_up_seat'],
                        'open_box': ['box_lid'],
                        'open_box2': ['box_lid'],
                        'take_shoes_out_of_box': ['box_lid'],
                        'close_box': ['box_lid'],
                        'open_drawer': ['drawer_top', 'drawer_middle', 'drawer_bottom'],
                        'close_drawer': ['drawer_top', 'drawer_middle', 'drawer_bottom'],
                        'open_drawer2': ['drawer_top', 'drawer_middle', 'drawer_bottom'],
                        'open_drawer3': ['drawer_top', 'drawer_middle', 'drawer_bottom'],
                        'open_drawer_long': ['drawer_top', 'drawer_middle_top', 'drawer_middle_bottom', 'drawer_bottom'],
                        'pick_and_lift': ['pick_and_lift_target', 'stack_blocks_distractor0', 'stack_blocks_distractor1'],
                        'pick_up_cup':['cup1_visual', 'cup2_visual'],
                        'stack_blocks':['stack_blocks_target_plane', 'stack_blocks_target0', 'stack_blocks_target1',
                                        'stack_blocks_target2', 'stack_blocks_target3', 'stack_blocks_distractor0',
                                        'stack_blocks_distractor1', 'stack_blocks_distractor2', 'stack_blocks_distractor3'],
                        'tower4': ['stack_blocks_target_plane', 'stack_blocks_target0', 'stack_blocks_target1',
                                         'stack_blocks_target2', 'stack_blocks_target3'],
                        'put_groceries_in_cupboard':['cupboard']+
                            [name.replace(' ', '_') for name in GROCERY_NAMES_in_put_groceries_in_cupboard],
                        'put_all_groceries_in_cupboard':['cupboard']+
                            [name.replace(' ', '_') for name in GROCERY_NAMES_in_put_all_groceries_in_cupboard],
                        'put_money_in_safe': ['dollar_stack', 'dummy_shelf2', 'dummy_shelf1', 'dummy_shelf0'],
                        'put_cube_in_safe': ['cube', 'dummy_shelf2', 'dummy_shelf1', 'dummy_shelf0'],
                        'slide_block_to_color_target': ['block', 'target1', 'target2', 'target3', 'target4'],
                        'close_jar': ['jar_lid0', 'jar0', 'jar1'],
                        'light_bulb_in': ['lamp_base', 'bulb_holder0', 'bulb_holder1'],
                        'put_item_in_drawer': ['item', 'drawer_top', 'drawer_middle', 'drawer_bottom'],
                        'put_items_in_drawer': ['block', 'cylinder', 'moon', 'drawer_top', 'drawer_middle', 'drawer_bottom'],
                        'turn_tap': ['tap_left', 'tap_right'],
                        'place_shape_in_shape_sorter': ['shape_sorter']+
                            [name.replace(' ', '_') for name in SHAPE_NAMES],
                        'push_buttons': ['push_buttons_target0', 'push_buttons_target1', 'push_buttons_target2'],
                        'push_buttons4': ['push_buttons_target0', 'push_buttons_target1',
                                          'push_buttons_target2', 'push_buttons_target3'],
                        'place_cups': ['mug0', 'mug1', 'mug2', 'place_cups_holder_spoke0', 'place_cups_holder_spoke1',
                                       'place_cups_holder_spoke2'],
                        'place_wine_at_rack_location': ['wine_bottle', 'success_middle', 'success_left', 'success_right'],
                        'sweep_to_dustpan_of_size': ['broom', 'dustpan_tall', 'dustpan_short', 'dirt0', 'dirt1',
                                                     'dirt2', 'dirt3', 'dirt4'],
                        'insert_onto_square_peg': ['square_ring', 'pillar0', 'pillar1', 'pillar2'],
                        'meat_off_grill': ['grill', 'success', 'steak', 'chicken'],
                        'basketball_in_hoop': ['ball', 'basket_ball_hoop_respondable'],
                        'empty_dishwasher': ['dishwasher', 'dishwasher_door'],
                        'get_ice_from_fridge': ['cup', 'fridge_visual', 'tongue'],
                        'hockey': ['hockey_stick', 'hockey_ball', 'hockey_goal'],
                        'meat_on_grill': ['grill', 'steak', 'chicken'],
                        'move_hanger': ['clothes_hanger0'],
                        'wipe_desk': ['sponge'],
                        'slide_block_to_target': ['block', 'success'],
                        'turn_oven_on': ['oven_knob_joint'],
                        'straighten_rope': ['head', 'tail', 'success_head', 'success_head'],
                        'setup_chess': [f'{color}_{piece}_dynamic' for color in ['white', 'black'] for piece in PIECES],
                        'scoop_with_spatula': ['scoop_with_spatula_spatula', 'Cuboid'],
                        'lamp_on':['push_button_target'],
                        'pick_and_lift_cylinder': ['pick_and_lift_target', 'distractor0', 'distractor1'],
                        'pick_and_lift_star': ['pick_and_lift_target', 'distractor0', 'distractor1'],
                        'pick_and_lift_moon': ['pick_and_lift_target', 'distractor0', 'distractor1'],
                        'pick_and_lift_toy': ['pick_and_lift_target', 'distractor0', 'distractor1']}

def object_name(task, colors):
    # Find exact match
    color_dict = {tuple(rgb): name for name, rgb in COLORS}
    matched_colors = [color_dict.get(color) for color in colors]
    assert len(matched_colors) == len(colors)
    if task == 'stack_cups':
        object_names = [f'{matched_colors[0]} cup', f'{matched_colors[1]} cup', f'{matched_colors[2]} cup']
    elif task == 'push_button':
        object_names = [f'{matched_colors[0]} button']
    elif task == 'reach_and_drag':
        object_names = ['stick', 'cube', f'{matched_colors[2]} target',
                        f'{matched_colors[3]} target', f'{matched_colors[4]} target', f'{matched_colors[5]} target']
    elif task in {'close_fridge', 'close_fridge2', 'open_fridge'}:
        object_names = ['fridge door']
    elif task in {'close_laptop_lid', 'close_laptop_lid2', 'open_laptop_lid'}:
        object_names = ['laptop lid']
    elif task in {'close_microwave', 'close_microwave2', 'open_microwave'}:
        object_names = ['microwave door']
    elif task == 'close_grill':
        object_names = ['grill handle']
    elif task in {'open_door', 'open_door2', 'close_door'}:
        object_names = ['door handle']
    elif task in {'open_box', 'close_box', 'open_box2', 'take_shoes_out_of_box'}:
        object_names = ['box lid']
    elif task == 'toilet_seat_up':
        object_names = ['toilet seat']
    elif task in {'open_drawer', 'open_drawer2', 'open_drawer3', 'close_drawer'}:
        object_names = ['top drawer', 'middle drawer', 'bottom drawer']
    elif task == 'open_drawer_long':
        object_names = ['top drawer', 'middle top drawer', 'middle bottom drawer', 'bottom drawer']
    elif task == 'pick_and_lift':
        object_names = [f'{matched_colors[0]} block', f'{matched_colors[1]} block', f'{matched_colors[2]} block']
    elif task == 'pick_up_cup':
        object_names = [f'{matched_colors[0]} cup', f'{matched_colors[1]} cup']
    elif task == 'stack_blocks':
        object_names = [f'target', f'first {matched_colors[1]} block', f'second {matched_colors[2]} block',
                        f'third {matched_colors[3]} block', f'forth {matched_colors[4]} block',
                        f'first {matched_colors[5]} block', f'second {matched_colors[6]} block',
                        f'third {matched_colors[7]} block', f'forth {matched_colors[8]} block']
    elif task == 'tower4':
        object_names = [f'target', f'first {matched_colors[1]} block', f'second {matched_colors[2]} block',
                        f'third {matched_colors[3]} block', f'forth {matched_colors[4]} block']
    elif task == 'put_groceries_in_cupboard':
        object_names = ['cupboard']+GROCERY_NAMES_in_put_groceries_in_cupboard
    elif task == 'put_all_groceries_in_cupboard':
        object_names = ['cupboard']+GROCERY_NAMES_in_put_all_groceries_in_cupboard
    elif task == 'put_money_in_safe':
        object_names = ['money', 'top shelf', 'middle shelf', 'bottom shelf']
    elif task == 'put_cube_in_safe':
        object_names = ['cube', 'top shelf', 'middle shelf', 'bottom shelf']
    elif task == 'slide_block_to_color_target':
        object_names = [f'{matched_colors[0]} block', 'green target', 'blue target', 'pink target', 'yellow target']
    elif task == 'close_jar':
        object_names = ['jar lid', f'{matched_colors[1]} jar', f'{matched_colors[2]} jar']
    elif task == 'light_bulb_in':
        object_names = ['bulb bracket', f'{matched_colors[1]} bulb holder', f'{matched_colors[2]} bulb holder']
    elif task == 'put_item_in_drawer':
        object_names = ['item', 'top drawer', 'middle drawer', 'bottom drawer']
    elif task == 'put_items_in_drawer':
        object_names = ['block', 'cylinder', 'moon', 'top drawer', 'middle drawer', 'bottom drawer']
    elif task == 'turn_tap':
        object_names = ['left tap', 'right tap']
    elif task == 'place_shape_in_shape_sorter':
        object_names = ['shape sorter'] + SHAPE_NAMES
    elif task == 'push_buttons':
        object_names = [f'{matched_colors[0]} button', f'{matched_colors[1]} button', f'{matched_colors[2]} button']
    elif task == 'push_buttons4':
        object_names = [f'{matched_colors[0]} button', f'{matched_colors[1]} button',
                        f'{matched_colors[2]} button', f'{matched_colors[3]} button']
    elif task == 'place_cups':
        object_names = ['cup 1', 'cup 2', 'cup 3', 'cup holder 1', 'cup holder 2', 'cup holder 3']
    elif task == 'place_wine_at_rack_location':
        object_names = ['wine bottle', ' middle rack', 'left rack', 'right rack']
    elif task == 'sweep_to_dustpan_of_size':
        object_names = ['broom', 'tall dustpan', 'short dustpan', 'dirt 0', 'dirt 1', 'dirt 2', 'dirt 3', 'dirt 4']
    elif task == 'insert_onto_square_peg':
        object_names = ['square ring', f'{matched_colors[1]} spoke', f'{matched_colors[2]} spoke', f'{matched_colors[3]} spoke']
    elif task == 'meat_off_grill':
        object_names = ['grill', 'shelf', 'steak', 'chicken']
    elif task == 'basketball_in_hoop':
        object_names = ['ball', 'basketball hoop']
    elif task == 'empty_dishwasher':
        object_names = ['dishwasher', 'dishwasher door']
    elif task == 'get_ice_from_fridge':
        object_names = ['cup', 'fridge', 'tongue of the fridge']
    elif task == 'hockey':
        object_names = ['hockey stick', 'hockey ball', 'net']
    elif task == 'meat_on_grill':
        object_names = ['grill', 'steak', 'chicken']
    elif task == 'move_hanger':
        object_names = ['hanger']
    elif task == 'wipe_desk':
        object_names = ['sponge']
    elif task == 'slide_block_to_target':
        object_names = ['block', 'target']
    elif task == 'turn_oven_on':
        object_names = ['oven switch']
    elif task == 'straighten_rope':
        object_names = ['rope head', 'rope tail', 'rope head target', 'rope tail target']
    elif task == 'setup_chess':
        object_names = [f'{color} {piece}' for color in ['white', 'black'] for piece in PIECES]
    elif task == 'scoop_with_spatula':
        object_names = ['spatula', 'cube']
    elif task == 'lamp_on':
        object_names = ['button']
    elif task == 'pick_and_lift_cylinder':
        object_names = [f'{matched_colors[0]} cylinder', f'{matched_colors[1]} cylinder', f'{matched_colors[2]} cylinder']
    elif task == 'pick_and_lift_star':
        object_names = [f'{matched_colors[0]} star', f'{matched_colors[1]} star', f'{matched_colors[2]} star']
    elif task == 'pick_and_lift_moon':
        object_names = [f'{matched_colors[0]} moon', f'{matched_colors[1]} moon', f'{matched_colors[2]} moon']
    elif task == 'pick_and_lift_toy':
        object_names = [f'{matched_colors[0]} toy', f'{matched_colors[1]} toy', f'{matched_colors[2]} toy']
    return object_names


