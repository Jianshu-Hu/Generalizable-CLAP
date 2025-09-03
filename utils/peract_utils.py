# from https://github.com/NVlabs/RVT/blob/master/rvt/utils/peract_utils.py
import torch
from libs.peract_colab.arm.utils import stack_on_channel
import numpy as np
from rlbench.demo import Demo
import logging
from typing import List

# Contants
# TODO: Unclear about the best way to handle them
CAMERAS = ["front", "left_shoulder", "right_shoulder", "wrist"]
SCENE_BOUNDS = [
    -0.3,
    -0.5,
    0.6,
    0.7,
    0.5,
    1.6,
]  # [x_min, y_min, z_min, x_max, y_max, z_max] - the metric volume to be voxelized
IMAGE_SIZE = 256
VOXEL_SIZES = [100]  # 100x100x100 voxels
LOW_DIM_SIZE = 4  # {left_finger_joint, right_finger_joint, gripper_open, timestep}

DATA_FOLDER = "data"
EPISODE_FOLDER = "episode%d"
VARIATION_DESCRIPTIONS_PKL = "variation_descriptions.pkl"  # the pkl file that contains language goals for each demonstration
DEMO_AUGMENTATION_EVERY_N = 10  # sample n-th frame in demo
ROTATION_RESOLUTION = 5  # degree increments per axis
# settings
NUM_LATENTS = 512  # PerceiverIO latents


def _norm_rgb(x):
    return (x.float() / 255.0) * 2.0 - 1.0


def _preprocess_inputs(replay_sample, cameras, device):
    obs, pcds = [], []
    for n in cameras:
        if isinstance(replay_sample["%s_rgb" % n], np.ndarray):
            rgb = stack_on_channel(torch.from_numpy(replay_sample["%s_rgb" % n]).unsqueeze(0).unsqueeze(0).to(device))
            pcd = stack_on_channel(torch.from_numpy(replay_sample["%s_point_cloud" % n]).unsqueeze(0).unsqueeze(0).to(device))
        else:
            rgb = stack_on_channel(replay_sample["%s_rgb" % n])
            pcd = stack_on_channel(replay_sample["%s_point_cloud" % n])

        rgb = _norm_rgb(rgb)

        obs.append(
            [rgb, pcd]
        )  # obs contains both rgb and pointcloud (used in ARM for other baselines)
        pcds.append(pcd)  # only pointcloud
    return obs, pcds


# from libs/peract/helpers/demo_loading_utils.py
def keypoint_discovery(demo: Demo,
                       task_name: str,
                       stopping_delta=0.1,
                       method='heuristic') -> List[int]:
    episode_keypoints = []
    if method == 'heuristic':
        prev_gripper_open = demo[0].gripper_open
        stopped_buffer = 0
        for i, obs in enumerate(demo):
            stopped = _is_stopped(demo, i, obs, stopped_buffer, stopping_delta)
            stopped_buffer = 4 if stopped else stopped_buffer - 1
            if task_name == 'wipe_desk':
                sudden_change = _sudden_change(demo, i, obs)
                # If change in gripper, or end of episode.
                last = i == (len(demo) - 1)
                if i != 0 and (obs.gripper_open != prev_gripper_open or
                               last or stopped or sudden_change):
                    episode_keypoints.append(i)
            else:
                # If change in gripper, or end of episode.
                last = i == (len(demo) - 1)
                if i != 0 and (obs.gripper_open != prev_gripper_open or
                               last or stopped):
                    episode_keypoints.append(i)
            prev_gripper_open = obs.gripper_open
        if len(episode_keypoints) > 1 and (episode_keypoints[-1] - 1) == \
                episode_keypoints[-2]:
            episode_keypoints.pop(-2)
        logging.debug('Found %d keypoints.' % len(episode_keypoints),
                      episode_keypoints)
        # remove some unnecessary keypoints
        if task_name == 'straighten_rope' and len(episode_keypoints)==7:
            assert episode_keypoints[0] == 1
            del episode_keypoints[0]
        elif task_name == 'close_jar' and len(episode_keypoints)==7:
            assert episode_keypoints[0] == 1
            del episode_keypoints[0]
        elif task_name == 'close_jar' and len(episode_keypoints)==8:
            del episode_keypoints[5]
            del episode_keypoints[5]
        elif task_name == 'close_jar' and episode_keypoints[0] == 1:
            del episode_keypoints[0]
        elif task_name == 'put_groceries_in_cupboard' and len(episode_keypoints)==6:
            del episode_keypoints[4]
        elif task_name == 'put_item_in_drawer' and len(episode_keypoints)==12:
            del episode_keypoints[0]
            del episode_keypoints[0]
        elif task_name == 'put_items_in_drawer':
            if episode_keypoints[0] == 1:
                del episode_keypoints[0]
            if len(episode_keypoints)==23:
                del episode_keypoints[0]
        elif task_name == 'place_wine_at_rack_location':
            del episode_keypoints[2]
        elif task_name == 'place_cups':
            if len(episode_keypoints) == 7:
                del episode_keypoints[3]
            elif len(episode_keypoints) == 14:
                del episode_keypoints[3]
                del episode_keypoints[9]
            elif len(episode_keypoints) == 21:
                del episode_keypoints[3]
                del episode_keypoints[9]
                del episode_keypoints[15]
        elif task_name in {'close_laptop_lid', 'close_laptop_lid2'}:
            del episode_keypoints[1]
        elif task_name in {'open_laptop_lid'}:
            del episode_keypoints[3]
        # elif task_name == 'close_box':
        #     del episode_keypoints[2]
        elif task_name == 'turn_oven_on':
            del episode_keypoints[0]
        elif task_name == 'empty_dishwasher':
            del episode_keypoints[3]
        elif task_name == 'hockey':
            while episode_keypoints[-1] - episode_keypoints[-2] < 10:
                del episode_keypoints[-1]
            if len(episode_keypoints) == 5:
                episode_keypoints.insert(4, int(episode_keypoints[3]+0.4*(episode_keypoints[4]-episode_keypoints[3])))
        elif task_name == 'wipe_desk':
            if episode_keypoints[0] == 1:
                del episode_keypoints[0]
        elif task_name == 'close_grill':
            if episode_keypoints[0] == 1:
                del episode_keypoints[0]
        return episode_keypoints

    elif method == 'random':
        # Randomly select keypoints.
        episode_keypoints = np.random.choice(
            range(len(demo)),
            size=20,
            replace=False)
        episode_keypoints.sort()
        return episode_keypoints

    elif method == 'fixed_interval':
        # Fixed interval.
        episode_keypoints = []
        segment_length = len(demo) // 20
        for i in range(0, len(demo), segment_length):
            episode_keypoints.append(i)
        return episode_keypoints

    else:
        raise NotImplementedError


def _is_stopped(demo, i, obs, stopped_buffer, delta=0.1):
    next_is_not_final = i == (len(demo) - 2)
    gripper_state_no_change = (
            i < (len(demo) - 2) and
            (obs.gripper_open == demo[i + 1].gripper_open and
             obs.gripper_open == demo[i - 1].gripper_open and
             demo[i - 2].gripper_open == demo[i - 1].gripper_open))
    small_delta = np.allclose(obs.joint_velocities, 0, atol=delta)
    stopped = (stopped_buffer <= 0 and small_delta and
               (not next_is_not_final) and gripper_state_no_change)
    return stopped

def _sudden_change(demo, i, obs):
    if 0 < i < len(demo)-1:
        next_action = (demo[i+1].gripper_pose - obs.gripper_pose)[0:3]
        last_action = (obs.gripper_pose-demo[i-1].gripper_pose)[0:3]
        cos_sim = next_action.dot(last_action) / (np.linalg.norm(next_action) * np.linalg.norm(last_action))
        # print(f'{i}, {cos_sim}')
        return cos_sim < 0.2
    else:
        return False