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
from utils.vlm_utils import low_level_instruction, dataset_name, sampling_data_idx
from utils.peract_utils import EPISODE_FOLDER, VARIATION_DESCRIPTIONS_PKL, keypoint_discovery

def prepare_rlbench_dataset(args):
    if args.prepare_val:
        # create keypoints only validation set
        data_path = config.DATA_DIR + '/val/' + args.task_name + f'/variation{args.task_variation}/episodes'
        assert args.sampling_method == 2
        # note that if you want to change the setting of creating the validation set,
        # you need to change the name of validation set in train.py correspondingly.
        episode_num = len(os.listdir(data_path))
        print('make sure you generate more demonstrations for creating the validation set')
    else:
        data_path = config.DATA_DIR + '/train/' + args.task_name + f'/variation{args.task_variation}/episodes'
        episode_num = args.num_episodes

    episodes_range = range(episode_num)
    print(f'start preparing data with {episode_num} episodes in {data_path}')

    # data
    data_filename = dataset_name(config.DATA_DIR, args.task_name, args)
    print(f'the dataset will be saved at {data_filename}')
    data = []

    for d_idx in episodes_range:
        demo = get_stored_demo(data_path=data_path, index=d_idx)

        # get language goal from disk
        varation_descs_pkl_file = os.path.join(
            data_path, EPISODE_FOLDER % d_idx, VARIATION_DESCRIPTIONS_PKL
        )
        with open(varation_descs_pkl_file, "rb") as f:
            descs = pickle.load(f)

        # extract keypoints
        episode_keypoints = keypoint_discovery(demo, args.task_name)
        print(f'Load episode {d_idx}:' + descs[0] + '.')
        print('Episode keypoints: ')
        print(episode_keypoints)

        num_time_steps = len(os.listdir(os.path.join(data_path, EPISODE_FOLDER % d_idx, 'front_rgb')))
        sample_idx = sampling_data_idx(args.sampling_method, num_time_steps, episode_keypoints, aug_num=1)

        # label each image with a language instruction
        for idx, img_idx in enumerate(sample_idx):
            lang_instructions = low_level_instruction(descs[0], args.task_name, args.lang_level,
                                                      len(episode_keypoints), args.lang_aug)

            if len(lang_instructions) != len(episode_keypoints):
                raise ValueError('The number of keypoints and the number of sub-steps do not match!'
                                 ' Please double check the demos')

            img_path = os.path.join(data_path, EPISODE_FOLDER % d_idx, 'front_rgb', f'{img_idx}.png')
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


if __name__ == '__main__':
    # Create argument parser
    parser = argparse.ArgumentParser(description="args for preparing dataset")

    # Define two arguments
    parser.add_argument("--data_type", type=str, default='lang_plan')
    parser.add_argument("--task_name", type=str, default='stack_cups')
    parser.add_argument("--task_variation", type=int, default=0)
    parser.add_argument("--num_episodes", type=int, default=100)
    parser.add_argument("--lang_level", type=int, default=1)
    parser.add_argument("--sampling_method", type=int, default=0)
    parser.add_argument("--lang_aug", action='store_true', default=False)
    parser.add_argument("--prepare_val", action='store_true', default=False)

    # Parse arguments
    args = parser.parse_args()
    prepare_rlbench_dataset(args)


