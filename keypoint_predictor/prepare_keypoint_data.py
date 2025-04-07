import os
import pickle
import json
import sys
import argparse
import torch
import numpy as np
import torchvision.transforms as transforms
from evalscope.metrics.metrics import sample_stddev
from torch.cuda.amp import autocast
import copy

sys.path.append('libs')
sys.path.append('utils')
sys.path.append('.')
from peract_colab.rlbench.utils import get_stored_demo
from peract.helpers.demo_loading_utils import keypoint_discovery
from peract.helpers.utils import extract_obs
from point_renderer.rvt_renderer import RVTBoxRenderer as BoxRenderer
import peract_utils, rvt_utils, augmentation, mvt_utils
from language_planner.prepare_language_data import low_level_instruction, cot_reasoning
import config

class KeypointData():
    def __init__(self, args):
        self.img_size = 224
        self.device = 'cuda:0'
        self.args = args
        self.cameras = peract_utils.CAMERAS
        self.scene_bounds = peract_utils.SCENE_BOUNDS
        # self._transform_augmentation_xyz =  np.array([0.125, 0.125, 0.125])
        # self._transform_augmentation_rpy = [0.0, 0.0, 45.0]
        self._transform_augmentation_xyz =  np.array([0., 0., 0.])
        self._transform_augmentation_rpy = [0.0, 0.0, 0.0]
        self.gt_hm_sigma = 1.5
        self.num_view = 3
        self.move_pc_in_bound = True
        self._place_with_mean = False
        self.to_pil = transforms.ToPILImage()

        self.renderer = BoxRenderer(
            device=self.device,
            img_size=(self.img_size, self.img_size),
            three_views=True,
            with_depth=True,
        )

        self.pixel_loc = torch.zeros(
            (self.num_view, 3, self.img_size, self.img_size)
        )
        self.pixel_loc[:, 0, :, :] = (
            torch.linspace(-1, 1, self.num_view).unsqueeze(-1).unsqueeze(-1)
        )
        self.pixel_loc[:, 1, :, :] = (
            torch.linspace(-1, 1, self.img_size).unsqueeze(0).unsqueeze(-1)
        )
        self.pixel_loc[:, 2, :, :] = (
            torch.linspace(-1, 1, self.img_size).unsqueeze(0).unsqueeze(0)
        )

    def get_pt_loc_on_img(self, pt, dyn_cam_info=None):
        """
        transform location of points in the local frame to location on the
        image
        :param pt: (bs, np, 3)
        :return: pt_img of size (bs, np, num_img, 2)
        """
        assert len(pt.shape) == 3
        bs, _np, x = pt.shape
        assert x == 3

        pt_img = self.renderer.get_pt_loc_on_img(
            pt, fix_cam=True, dyn_cam_info=dyn_cam_info
        )

        return pt_img

    def preprocess_imgs_to_pc(self, demo, action_gripper_pose, current_step_idx):
        # transfer rgbd images to point cloud

        obs_dict = extract_obs(
            demo,
            self.cameras,
            t=current_step_idx,
            prev_action=None,
            episode_length=25,
        )

        obs, pcd = peract_utils._preprocess_inputs(obs_dict, self.cameras, self.device)

        with torch.no_grad():
            pc, img_feat = rvt_utils.get_pc_img_feat(
                obs,
                pcd,
            )

            # augment the point cloud
            action_trans_con, action_rot, pc = augmentation.apply_se3_aug_con(
                pcd=pc,
                action_gripper_pose=action_gripper_pose,
                bounds=torch.tensor(self.scene_bounds),
                trans_aug_range=torch.tensor(self._transform_augmentation_xyz),
                rot_aug_range=torch.tensor(self._transform_augmentation_rpy),
            )
            action_trans_con = torch.tensor(action_trans_con).to(pc.device)

            # restrict the range of the point cloud
            pc, img_feat = rvt_utils.move_pc_in_bound(
                pc, img_feat, self.scene_bounds, no_op=not self.move_pc_in_bound
            )
            wpt = [x[:3] for x in action_trans_con]

            # normalize the point cloud
            wpt_local = []
            for _pc, _wpt in zip(pc, wpt):
                a, b = mvt_utils.place_pc_in_cube(
                    _pc,
                    _wpt,
                    with_mean_or_bounds=self._place_with_mean,
                    scene_bounds=None if self._place_with_mean else self.scene_bounds,
                )
                wpt_local.append(a.unsqueeze(0))

            wpt_local = torch.cat(wpt_local, axis=0)

            pc = [
                mvt_utils.place_pc_in_cube(
                    _pc,
                    with_mean_or_bounds=self._place_with_mean,
                    scene_bounds=None if self._place_with_mean else self.scene_bounds,
                )[0]
                for _pc in pc
            ]

        return pc, img_feat, wpt_local

    def render(self, pc, img_feat):
        with torch.no_grad():
            dyn_cam_info_itr = (None,) * len(pc)
            img = [
                self.renderer(
                    _pc,
                    torch.cat((_pc, _img_feat), dim=-1),
                    fix_cam=True,
                    dyn_cam_info=(_dyn_cam_info,)
                    if not (_dyn_cam_info is None)
                    else None,
                ).unsqueeze(0)
                for (_pc, _img_feat, _dyn_cam_info) in zip(
                    pc, img_feat, dyn_cam_info_itr
                )
            ]

        img = torch.cat(img, 0)
        img = img.permute(0, 1, 4, 2, 3)

        bs = img.shape[0]
        pixel_loc = self.pixel_loc.to(img.device)
        img = torch.cat(
            (img, pixel_loc.unsqueeze(0).repeat(bs, 1, 1, 1, 1)), dim=2
        )

        return img

    def prepare_single_data(self, idx, img_idx, episode_keypoints, demo, current_episode_render_img_path, descs,
                            task_name, lang_instructions):
        current_step_idx = next((i for i, val in enumerate(episode_keypoints) if val > img_idx), -1)
        next_keypoint_step = episode_keypoints[current_step_idx]

        pc, img_feat, wpt_local = self.preprocess_imgs_to_pc(demo[img_idx],
                                                             torch.from_numpy(
                                                                 demo[next_keypoint_step].gripper_pose).unsqueeze(0).to(
                                                                 self.device),
                                                             current_step_idx)

        img = self.render(pc=pc, img_feat=img_feat)
        # for visualization
        # np.save(f'img_{img_idx}.npy', img.cpu().numpy())

        wpt_img = self.get_pt_loc_on_img(
            wpt_local.unsqueeze(1)
        )

        # for visualization
        # action_trans = mvt_utils.generate_hm_from_pt(
        #     wpt_img.reshape(-1, 2),
        #     (self.img_size, self.img_size),
        #     sigma=self.gt_hm_sigma,
        #     thres_sigma_times=3,
        # )
        # action_trans = action_trans.view(1, self.num_view, self.img_size * self.img_size).transpose(1, 2).clone()
        # np.save(f'action_trans_{img_idx}.npy', action_trans.cpu().numpy())

        different_view_path = []
        for view in range(img.size(1)):
            img_path = os.path.join(current_episode_render_img_path, f'{idx}_{img_idx}_{config.VIEW_NAME[view]}_rgb.png')
            different_view_path.append(img_path)
            pil_image = self.to_pil(img[0, view, 3:6])
            pil_image.save(img_path)

        wpt_img_numpy = (wpt_img.cpu().numpy()[0, 0]).astype(int)
        if self.args.prepare_lang:
            new_sample = {"messages": [{"role": "user",
                                        "content": "<image><image><image> Here are the different views of"
                                                   " the scene where a robot arm trying to " + descs[0] +
                                                   ". What is the next step?"},
                                       {"role": "assistant",
                                        "content": lang_instructions[current_step_idx]}],
                          "images": different_view_path}
        else:
            if self.args.cot == 1:
                cot_reason = cot_reasoning(descs[0], task_name, self.args.lang_level, self.args.cot,
                                           lang_instructions[current_step_idx], wpt_img_numpy)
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
                                                       f" the scene where a robot arm {descs[0]}."
                                                       f" What is the next step and "
                                                       f"what are the keypoints in each view?"},
                                           {"role": "assistant",
                                            "content": f'<think> {cot_reason[current_step_idx]} </think> '
                                                       f'<answer> The next step is {lang_instructions[current_step_idx]}'
                                                       f' and the keypoints are {wpt_img_numpy[0]}, {wpt_img_numpy[1]}, {wpt_img_numpy[2]} </answer>'}],
                              "images": different_view_path}
            elif self.args.cot == 2:
                new_sample = {"messages": [
                    {"role": "user",
                     "content": f"<image><image><image> Here are the different views of"
                                f" the scene where a robot arm {descs[0]}."
                                f" What is the next step and "
                                f"what are the keypoints in each view?"},
                    {"role": "assistant",
                     "content": f'The next step is {lang_instructions[current_step_idx]}'
                                f' And the keypoints are {wpt_img_numpy[0]}, {wpt_img_numpy[1]}, {wpt_img_numpy[2]}'}],
                    "images": different_view_path}
            elif self.args.cot == 0:
                new_sample = {"messages": [{"role": "user",
                                            "content": "<image><image><image> Here are the different views of"
                                                       " the scene where " + lang_instructions[current_step_idx] +
                                                       " What are the keypoints in each view?"},
                                           {"role": "assistant",
                                            "content": f'{wpt_img_numpy[0]}, {wpt_img_numpy[1]}, {wpt_img_numpy[2]}'}],
                              "images": different_view_path}
        return new_sample
    def prepare_rlbench_dataset(self):
        task_name = self.args.task_name
        data_path = config.DATA_DIR + '/train/' + task_name +'/all_variations/episodes'
        episode_num = args.num_episodes
        print(f'start preparing data with {episode_num} episodes in {data_path}')

        if self.args.prepare_lang:
            output_path_name = f'multi_view_lang_plan'
        else:
            output_path_name = f'keypoints'
        if self.args.lang_level != 1:
            output_path_name += f'_lang_level_{self.args.lang_level}'
        if self.args.cot > 0:
            output_path_name += f'_cot_{self.args.cot}'
        if self.args.sampling_method != 0:
            output_path_name += f'_sampling_{self.args.sampling_method}'
        if self.args.aug_num > 1:
            output_path_name += f'_aug_{self.args.aug_num}'
        output_data_path = (config.DATA_DIR + '/train/' + task_name +f'/{output_path_name}/')

        render_img_path = output_data_path + 'episodes/'
        data_filename = output_data_path + f'keypoints.jsonl'
        print(f'rendered images and created training data will be stored at {output_data_path}')

        episode_folder = 'episode%d'
        variation_desriptions_pkl = 'variation_descriptions.pkl'

        # data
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

            lang_instructions = low_level_instruction(descs[0], task_name, self.args.lang_level)

            current_episode_render_img_path = os.path.join(render_img_path, episode_folder % d_idx)
            if not os.path.exists(current_episode_render_img_path):
                os.makedirs(current_episode_render_img_path)

            if self.args.sampling_method == 0:
                # one sample per time index
                num_time_steps = len(os.listdir(os.path.join(data_path, episode_folder % d_idx, 'front_rgb')))
                sample_idx = list(range(num_time_steps))*self.args.aug_num
            elif self.args.sampling_method == 1:
                # every k sample
                k = 5
                num_time_steps = len(os.listdir(os.path.join(data_path, episode_folder % d_idx, 'front_rgb')))
                sample_idx = list(range(0, num_time_steps, k))*self.args.aug_num
            elif self.args.sampling_method == 2:
                # keypoint only
                sample_idx = copy.deepcopy(episode_keypoints)
                sample_idx.pop()
                sample_idx.insert(0, 0)
                sample_idx = sample_idx*self.args.aug_num
            elif args.sampling_method == 3:
                # remove several samples right before the keypoints to avoid wrong predictions.
                num_time_steps = len(os.listdir(os.path.join(data_path, episode_folder % d_idx, 'front_rgb')))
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
                sample_idx = sample_idx*self.args.aug_num
            elif args.sampling_method == 4:
                # only add samples right after the keypoints to avoid wrong predictions.
                one_step_before_keypoint = copy.deepcopy(episode_keypoints)
                one_step_before_keypoint.pop()
                one_step_before_keypoint.insert(0, 0)

                time_idx_bias = 5
                sample_idx = []
                for _idx in one_step_before_keypoint:
                    for bias in range(time_idx_bias):
                        sample_idx.append(_idx + bias)
                sample_idx = sample_idx*self.args.aug_num
            print(f'use these samples for generating the training data: {sample_idx}')
            # label multi-view images with corresponding keypoint positions
            for idx, img_idx in enumerate(sample_idx):
                # Add new key-value pair
                new_sample = self.prepare_single_data(idx, img_idx, episode_keypoints, demo,
                                                      current_episode_render_img_path, descs,
                                                      task_name, lang_instructions)
                data.append(new_sample)

        # Write updated data back to the file
        with open(data_filename, "w") as f:
            for item in data:
                f.write(json.dumps(item) + "\n")

if __name__ == '__main__':
    # Create argument parser
    parser = argparse.ArgumentParser(description="args for preparing dataset")

    # Define two arguments
    parser.add_argument("--task_name", type=str, default='stack_cups')
    parser.add_argument("--num_episodes", type=int, default=100)
    parser.add_argument("--lang_level", type=int, default=1)
    parser.add_argument("--prepare_lang", action='store_true', default=False)
    parser.add_argument("--cot", type=int, default=0)
    parser.add_argument("--sampling_method", type=int, default=0)
    parser.add_argument("--aug_num", type=int, default=1)


    # Parse arguments
    args = parser.parse_args()
    keypoint_data = KeypointData(args)
    keypoint_data.prepare_rlbench_dataset()


