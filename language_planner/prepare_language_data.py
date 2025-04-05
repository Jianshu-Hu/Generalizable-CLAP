import os
import pickle
import json
import sys
import argparse
import copy

sys.path.append('libs')
sys.path.append('.')
import config
from peract_colab.rlbench.utils import get_stored_demo
from peract.helpers.demo_loading_utils import keypoint_discovery

def prepare_rlbench_dataset(args):
    task_name = args.task_name
    data_path = config.DATA_DIR + '/train/' + task_name +'/all_variations/episodes'
    episode_folder = 'episode%d'
    variation_desriptions_pkl = 'variation_descriptions.pkl'
    episode_num = args.num_episodes
    print(f'start preparing data with {episode_num} episodes in {data_path}')

    # data
    output_data_name = f'lang_plan'
    if args.lang_level != 1:
        output_data_name += f'_lang_level_{args.lang_level}'
    if args.sampling_method != 0:
        output_data_name += f'_sampling_{args.sampling_method}'
    data_filename = config.DATA_DIR + '/train/' + task_name + f"/{output_data_name}.jsonl"
    data = []

    for d_idx in range(episode_num):
        demo = get_stored_demo(data_path=data_path, index=d_idx)

        # get language goal from disk
        varation_descs_pkl_file = os.path.join(
            data_path, episode_folder % d_idx, variation_desriptions_pkl
        )
        with open(varation_descs_pkl_file, "rb") as f:
            descs = pickle.load(f)

        # extract keypoints
        episode_keypoints = keypoint_discovery(demo)
        print(f'Load episode {d_idx}:' + descs[0] + '.')
        print('Episode keypoints: ')
        print(episode_keypoints)

        lang_instructions = low_level_instruction(descs[0], task_name, args.lang_level)

        if len(lang_instructions) != len(episode_keypoints):
            raise ValueError('The number of keypoints and the number of sub-steps do not match!'
                             ' Please double check the demos')

        if args.sampling_method == 0:
            # one sample per time index
            num_time_steps = len(os.listdir(os.path.join(data_path, episode_folder % d_idx, 'front_rgb')))
            sample_idx = list(range(num_time_steps))
        elif args.sampling_method == 1:
            # every k sample
            k = 5
            num_time_steps = len(os.listdir(os.path.join(data_path, episode_folder % d_idx, 'front_rgb')))
            sample_idx = list(range(0, num_time_steps, k))
        elif args.sampling_method == 2:
            # keypoint only
            sample_idx = copy.deepcopy(episode_keypoints)
            sample_idx.pop()
            sample_idx.insert(0, 0)
        elif args.sampling_method == 3:
            # remove several samples right before the keypoints to avoid wrong predictions.
            num_time_steps = len(os.listdir(os.path.join(data_path, episode_folder % d_idx, 'front_rgb')))
            time_idx_bias = 3
            sample_idx = []
            for _idx in range(num_time_steps):
                exclude = False
                for keyp in episode_keypoints:
                    if keyp-time_idx_bias <= _idx < keyp:
                        exclude = True
                        break
                if not exclude:
                    sample_idx.append(_idx)
        elif args.sampling_method == 4:
            # only add samples right after the keypoints to avoid wrong predictions.
            one_step_before_keypoint = copy.deepcopy(episode_keypoints)
            one_step_before_keypoint.pop()
            one_step_before_keypoint.insert(0, 0)

            time_idx_bias = 5
            sample_idx = []
            for _idx in one_step_before_keypoint:
                for bias in range(time_idx_bias):
                    sample_idx.append(_idx+bias)
        print(f'use these samples for generating the training data: {sample_idx}')

        # label each image with a language instruction
        for idx, img_idx in enumerate(sample_idx):
            img_path = os.path.join(data_path, episode_folder % d_idx, 'front_rgb', f'{img_idx}.png')
            current_lang_idx = next((i for i, val in enumerate(episode_keypoints) if val > img_idx), -1)
            new_sample = {"messages": [{"role": "user",
                                        "content": "<image>What is the next step for solving the task: "+descs[0]+'?'},
                                       {"role": "assistant",
                                        "content": lang_instructions[current_lang_idx]}],
                          "images": [os.path.abspath(img_path)]}
            # Add new key-value pair
            data.append(new_sample)

    # Write updated data back to the file
    with open(data_filename, "w") as f:
        for item in data:
            f.write(json.dumps(item) + "\n")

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
    else:
        raise ValueError('not implemented')

    return lang_instruct

def cot_reasoning(lang_goal, task_name, lang_level, cot_type, step_lang, keypoints):
    if task_name == 'stack_cups':
        colors = [lang_goal.split()[2], lang_goal.split()[6], lang_goal.split()[-2]]
        if lang_level == 1:
            if cot_type == 1:
                scene_description = f'There are {colors[0]}, {colors[1]}, {colors[2]} cups in the scene. Currently,'
                step_process = [
                    f"The gripper is far away from the {colors[0]} cup.",
                    f"The gripper is close to the {colors[0]} cup but has not grasped the {colors[0]} cup .",
                    f"The arm has grasped the {colors[0]} cup.",
                    f"The {colors[0]} cup has been lifted.",
                    f"The {colors[0]} cup is well aligned with the {colors[2]} cup",
                    f"The {colors[0]} cup has been stacked on the {colors[2]} cup.",
                    f"The gripper is close to the {colors[1]} cup.",
                    f"The arm has grasped the {colors[1]} cup.",
                    f"The {colors[1]} cup has been lifted.",
                    f"The {colors[1]} cup is well aligned with the stack."]
                step_answer = f' So, to solve the task, the next step is {step_lang}'
                keypoint_answer = (f'In the multi-view images, the keypoints related to this next step are relatively '
                                   f'{keypoints[0]}, {keypoints[1]}, {keypoints[2]} .')

                final_cot = [scene_description + _step + step_answer + keypoint_answer for _step in step_process]

    return final_cot


if __name__ == '__main__':
    # Create argument parser
    parser = argparse.ArgumentParser(description="args for preparing dataset")

    # Define two arguments
    parser.add_argument("--task_name", type=str, default='stack_cups')
    parser.add_argument("--num_episodes", type=int, default=100)
    parser.add_argument("--lang_level", type=int, default=1)
    parser.add_argument("--sampling_method", type=int, default=0)


    # Parse arguments
    args = parser.parse_args()
    prepare_rlbench_dataset(args)


