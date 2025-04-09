import os
import copy
import config

# set the name of the dataset
def dataset_name(data_dir, task_name, args):
    assert args.data_type in ['lang_plan', 'multi_view_lang_plan', 'keypoints', 'lang_keypoints']
    if hasattr(args, 'prepare_val') and args.prepare_val:
        output_data_name = f'val_{args.data_type}'
    else:
        output_data_name = f'{args.data_type}'

    if hasattr(args, 'lang_level') and args.lang_level != 1:
        output_data_name += f'_lang_level_{args.lang_level}'
    if hasattr(args, 'cot') and args.cot > 0:
        output_data_name += f'_cot_{args.cot}'
    if hasattr(args, 'sampling_method') and args.sampling_method != 0:
        output_data_name += f'_sampling_{args.sampling_method}'
    if hasattr(args, 'aug_num') and args.aug_num > 1:
        output_data_name += f'_aug_{args.aug_num}'

    if args.data_type == 'lang_plan':
        data_filename = data_dir + '/train/' + task_name + f"/{output_data_name}.jsonl"
    elif args.data_type in ['multi_view_lang_plan', 'keypoints', 'lang_keypoints']:
        data_filename  = data_dir + '/train/' + task_name + f'/{output_data_name}/'
    return data_filename

# according to the keypoints, choose the indices of frames used for training
def sampling_data_idx(sampling_method, num_time_steps, episode_keypoints, aug_num=1):
    if sampling_method == 0:
        # one sample per time index
        sample_idx = list(range(num_time_steps))*aug_num
    elif sampling_method == 1:
        # every k sample
        k = 5
        sample_idx = list(range(0, num_time_steps, k))*aug_num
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
        for _idx in one_step_before_keypoint:
            for bias in range(time_idx_bias):
                sample_idx.append(_idx + bias)
        sample_idx = sample_idx*aug_num
    print(f'use these samples for generating the training data: {sample_idx}')
    return sample_idx

# decompose the high-level language goal into low-level step language instruction.
def low_level_instruction(lang_goal, task_name, lang_level):
    if task_name == 'stack_cups':
        colors = [lang_goal.split()[2], lang_goal.split()[6], lang_goal.split()[-2]]
        if lang_level == 0:
            lang_instruct = ["The robot arm " + lang_goal]*10
        elif lang_level == 1:
            lang_instruct = [f"The robot arm begins its downward movement, positioning itself to grasp the {colors[0]} cup.",
                             f"The robot arm's gripper grasps the {colors[0]} cup firmly.",
                             f"The arm lifts the {colors[0]} cup above the table.",
                             f"The robot arm shifts the {colors[0]} cup, aligning it above the {colors[2]} cup.",
                             f"The arm lowers the {colors[0]} cup, releasing it to stack perfectly on top.",
                             f"The robot arm retracts and adjusts its position, preparing to grab the {colors[1]} cup.",
                             f"The robot arm approaches and grasps the {colors[1]} cup with its gripper.",
                             f"The arm lifts the {colors[1]} cup away from the surface.",
                             f"The robot arm aligns the {colors[1]} cup above the {colors[2]} cups.",
                             f"The arm lowers the {colors[1]} cup onto the stack, releasing it and completing the stacking task."]
        elif lang_level == 2:
            lang_instruct = [f"The robot arm grasps the {colors[0]} cup.",
                             f"The robot arm grasps the {colors[0]} cup.",
                             f"The arm stack the {colors[0]} cup onto the {colors[2]} cup.",
                             f"The arm stack the {colors[0]} cup onto the {colors[2]} cup.",
                             f"The arm stack the {colors[0]} cup onto the {colors[2]} cup.",
                             f"The robot arm grasps the {colors[1]} cup.",
                             f"The robot arm grasps the {colors[1]} cup.",
                             f"The arm stack the {colors[1]} cup onto the {colors[2]} cup.",
                             f"The arm stack the {colors[1]} cup onto the {colors[2]} cup.",
                             f"The arm stack the {colors[1]} cup onto the {colors[2]} cup."]
        elif lang_level == 3:
            lang_instruct = [f"The arm stack the {colors[0]} cup onto the {colors[2]} cup.",
                             f"The arm stack the {colors[0]} cup onto the {colors[2]} cup.",
                             f"The arm stack the {colors[0]} cup onto the {colors[2]} cup.",
                             f"The arm stack the {colors[0]} cup onto the {colors[2]} cup.",
                             f"The arm stack the {colors[0]} cup onto the {colors[2]} cup.",
                             f"The arm stack the {colors[1]} cup onto the {colors[2]} cup.",
                             f"The arm stack the {colors[1]} cup onto the {colors[2]} cup.",
                             f"The arm stack the {colors[1]} cup onto the {colors[2]} cup.",
                             f"The arm stack the {colors[1]} cup onto the {colors[2]} cup.",
                             f"The arm stack the {colors[1]} cup onto the {colors[2]} cup."]
    elif task_name == 'stack_four_cups':
        colors = [lang_goal.split()[2], lang_goal.split()[6], lang_goal.split()[10], lang_goal.split()[-2]]
        if lang_level == 1:
            lang_instruct = [
                f"The robot arm begins its downward movement, positioning itself to grasp the {colors[0]} cup.",
                f"The robot arm's gripper grasps the {colors[0]} cup firmly.",
                f"The arm lifts the {colors[0]} cup above the table.",
                f"The robot arm shifts the {colors[0]} cup, aligning it above the {colors[3]} cup.",
                f"The arm lowers the {colors[0]} cup, releasing it to stack perfectly on top.",
                f"The robot arm retracts and adjusts its position, preparing to grab the {colors[1]} cup.",
                f"The robot arm approaches and grasps the {colors[1]} cup with its gripper.",
                f"The arm lifts the {colors[1]} cup away from the surface.",
                f"The robot arm aligns the {colors[1]} cup above the {colors[3]} cups.",
                f"The arm lowers the {colors[1]} cup, releasing it to stack perfectly on top.",
                f"The robot arm retracts and adjusts its position, preparing to grab the {colors[2]} cup.",
                f"The robot arm approaches and grasps the {colors[2]} cup with its gripper.",
                f"The arm lifts the {colors[2]} cup away from the surface.",
                f"The robot arm aligns the {colors[2]} cup above the {colors[3]} cups.",
                f"The arm lowers the {colors[2]} cup onto the stack, releasing it and completing the stacking task."
            ]
        elif lang_level == 2:
            lang_instruct = [f"The robot arm grasps the {colors[0]} cup.",
                             f"The robot arm grasps the {colors[0]} cup.",
                             f"The arm stack the {colors[0]} cup onto the {colors[3]} cup.",
                             f"The arm stack the {colors[0]} cup onto the {colors[3]} cup.",
                             f"The arm stack the {colors[0]} cup onto the {colors[3]} cup.",
                             f"The robot arm grasps the {colors[1]} cup.",
                             f"The robot arm grasps the {colors[1]} cup.",
                             f"The arm stack the {colors[1]} cup onto the {colors[3]} cup.",
                             f"The arm stack the {colors[1]} cup onto the {colors[3]} cup.",
                             f"The arm stack the {colors[1]} cup onto the {colors[3]} cup.",
                             f"The robot arm grasps the {colors[2]} cup.",
                             f"The robot arm grasps the {colors[2]} cup.",
                             f"The arm stack the {colors[2]} cup onto the {colors[3]} cup.",
                             f"The arm stack the {colors[2]} cup onto the {colors[3]} cup.",
                             f"The arm stack the {colors[2]} cup onto the {colors[3]} cup."
                             ]
    elif task_name == 'insert_onto_square_peg':
        color = lang_goal.split()[-2]
        if lang_level == 1:
            lang_instruct = [f"The robot arm begins to lower itself towards the ring on the table.",
                             f"The robot arm descends further to grasp the ring on the table.",
                             f"The robot arm lifts the ring off the table.",
                             f"The robot arm moves the ring to align with the {color} spoke",
                             f"The robot arm lowers carefully while adjusting its angle to place the ring onto the {color} spoke, then release the ring."]
    elif task_name == 'open_drawer':
        option = lang_goal.split()[-2]
        if lang_level == 1:
            lang_instruct = [f"The robot arm begins to lower itself to align the gripper with the {option} handle of the drawer.",
                             f"The robot arm grasp the {option} handle of the drawer.",
                             f"The robot arm pull the handle to open the drawer."]
    else:
        raise ValueError('not implemented')

    return lang_instruct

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
                  current_step_idx=None, wpt_img_numpy=None,
                  different_view_path=None, img_bytes_list=None, inference=False):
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
        new_sample = {"messages": [{"role": "user",
                                    "content": "<image><image><image> Here are the different views of"
                                               " the scene where " + step_lang_goal +
                                               " What are the keypoints in each view?"}],
                      "images": images}
        if not inference:
            # for creating training data, we need to provide the answer
            new_sample['messages'].append({"role": "assistant",
                                    "content": f'{wpt_img_numpy[0]}, {wpt_img_numpy[1]}, {wpt_img_numpy[2]}'})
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
                            f' And the keypoints are {wpt_img_numpy[0]}, {wpt_img_numpy[1]}, {wpt_img_numpy[2]}'})
        elif args.cot == 2:
            new_sample = {"messages": [{"role": "system",
                                        "content": "A conversation between User and Assistant."
                                                   " The user asks a question, and the Assistant solves it."
                                                   " The assistant first thinks about the reasoning process"
                                                   " in the mind and then provides the user with the answer."
                                                   " The reasoning process and answer are enclosed within"
                                                   " <think> </think> and <answer> </answer> tags, respectively,"
                                                   " i.e., <think> reasoning process here </think>"
                                                   " <answer> answer here </answer>."},
                                       {"role": "user",
                                        "content": f"<image><image><image> Here are the different views of"
                                                   f" the scene where a robot arm {lang_goal}."
                                                   f" What is the next step and "
                                                   f"what are the keypoints in each view?"}],
                          "images": images}
            if not inference:
                cot_reason = cot_reasoning(lang_goal, args.task_name, args.lang_level, args.cot,
                                           step_lang_goal, wpt_img_numpy)
                # for creating training data, we need to provide the answer
                new_sample['messages'].append({"role": "assistant",
                    "content": f'<think> {cot_reason[current_step_idx]} </think> '
                               f'<answer> The next step is {step_lang_goal}'
                               f' And the keypoints are {wpt_img_numpy[0]}, {wpt_img_numpy[1]}, {wpt_img_numpy[2]} </answer>'})

    return new_sample