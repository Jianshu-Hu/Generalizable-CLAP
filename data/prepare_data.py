import os
import pickle
import json

from utils.rlbench_utils import get_stored_demo
# from peract.helpers.demo_loading_utils import keypoint_discovery

def prepare_rlbench_dataset():
    task_name = 'stack_cups'
    data_path = 'data/rlbench_dataset/' + task_name +'/all_variations/episodes'
    episode_folder = 'episode%d'
    variation_desriptions_pkl = 'variation_descriptions.pkl'
    episode_num = 1

    # data
    data_filename = data_path + "/data.json"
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
        print(descs[0] + '. Episode keypoints: ')
        print(episode_keypoints)

        lang_instructions = low_level_instruction(descs[1], task_name)

        # label each image with a language instruction
        for img_idx in range(len(os.listdir(os.path.join(
            data_path, episode_folder % d_idx, 'front_rgb'
        )))):
            new_sample = {"messages": [{"role": "user", "content": "<image>What is the current step for solving?"+descs[0]},
                                       {"role": "assistant", "content": ""}],
                          "images": ["/xxx/x.jpg"]}
            # Add new key-value pair
            data.append(new_sample)

    # Write updated data back to the file
    with open(data_filename, "w") as file:
        json.dump(data, file)

def low_level_instruction(lang_goal, task_name):
    if task_name == 'stack_cups':
        colors = [lang_goal.split()[2], lang_goal.split()[6], lang_goal.split()[-2]]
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
    else:
        raise ValueError('not implemented')

    return lang_instruct

if __name__ == '__main__':
    prepare_rlbench_dataset()


