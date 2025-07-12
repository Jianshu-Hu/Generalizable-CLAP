import os
import pickle
import json
import sys
import argparse
import torch
import numpy as np
import torchvision.transforms as transforms

sys.path.append('libs')
sys.path.append('utils')
sys.path.append('.')
from peract_colab.rlbench.utils import get_stored_demo
from peract_utils import keypoint_discovery
from peract.helpers.utils import extract_obs
from point_renderer.rvt_renderer import RVTBoxRenderer as BoxRenderer
import peract_utils, rvt_utils, augmentation, mvt_utils
import config
from utils.vlm_utils import dataset_name, sampling_data_idx, low_level_instruction, keypoint_data, TASK_RELATED_OBJECTS
from utils.peract_utils import EPISODE_FOLDER, VARIATION_DESCRIPTIONS_PKL, IMAGE_SIZE

class KeypointData():
    def __init__(self, args):
        self.img_size = 224
        self.device = 'cuda:0'
        self.args = args
        self.cameras = peract_utils.CAMERAS
        self.scene_bounds = peract_utils.SCENE_BOUNDS
        self._transform_augmentation_xyz =  np.array([0.125, 0.125, 0.125])
        self._transform_augmentation_rpy = [0.0, 0.0, 45.0]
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

    def preprocess_imgs_to_pc(self, demo, current_gripper_pose, action_gripper_pose, current_step_idx,
                              obj_pose):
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
            action_trans_con, action_rot, pc, current_trans_con, obj_trans_con = augmentation.apply_se3_aug_con(
                pcd=pc,
                action_gripper_pose=action_gripper_pose,
                bounds=torch.tensor(self.scene_bounds),
                trans_aug_range=torch.tensor(self._transform_augmentation_xyz),
                rot_aug_range=torch.tensor(self._transform_augmentation_rpy),
                gripper_pose=current_gripper_pose,
                obj_pose=obj_pose
            )
            action_trans_con = torch.tensor(action_trans_con).to(pc.device)
            current_trans_con = torch.tensor(current_trans_con).to(pc.device)
            obj_trans_con = torch.tensor(obj_trans_con).to(pc.device)

            # restrict the range of the point cloud
            pc, img_feat = rvt_utils.move_pc_in_bound(
                pc, img_feat, self.scene_bounds, no_op=not self.move_pc_in_bound
            )
            wpt = [x[:3] for x in action_trans_con]
            current_wpt = [x[:3] for x in current_trans_con]
            obj_wpt = [x[:3] for x in obj_trans_con]

            # normalize the point cloud
            wpt_local = []
            current_wpt_local = []
            obj_wpt_local = []

            for _pc, _wpt, _current_wpt in zip(pc, wpt, current_wpt):
                place_wpt = [_wpt, _current_wpt]
                for _ in obj_wpt:
                    place_wpt.append(_)
                a, b = mvt_utils.place_pc_in_cube(
                    _pc,
                    place_wpt,
                    with_mean_or_bounds=self._place_with_mean,
                    scene_bounds=None if self._place_with_mean else self.scene_bounds,
                )
                wpt_local.append(a[0].unsqueeze(0))
                current_wpt_local.append(a[1].unsqueeze(0))
                for idx in range(2, len(a)):
                    obj_wpt_local.append(a[idx].unsqueeze(0))

            wpt_local = torch.cat(wpt_local, axis=0)
            current_wpt_local = torch.cat(current_wpt_local, axis=0)
            obj_wpt_local = torch.cat(obj_wpt_local, axis=0)

            pc = [
                mvt_utils.place_pc_in_cube(
                    _pc,
                    with_mean_or_bounds=self._place_with_mean,
                    scene_bounds=None if self._place_with_mean else self.scene_bounds,
                )[0]
                for _pc in pc
            ]

        return pc, img_feat, wpt_local, current_wpt_local, obj_wpt_local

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

        current_gripper_pose = torch.from_numpy(demo[img_idx].gripper_pose).unsqueeze(0).to(self.device)
        action_gripper_pose = torch.from_numpy(demo[next_keypoint_step].gripper_pose).unsqueeze(0).to(self.device)

        obj_name = TASK_RELATED_OBJECTS[self.args.task_name]
        obj_pose = [torch.tensor(demo[img_idx].misc[_obj_name]).to(self.device) for _obj_name in obj_name]
        obj_color = [tuple(demo[img_idx].misc[_obj_name][3:]) for _obj_name in obj_name]
        obj_pose = torch.stack(obj_pose)
        pc, img_feat, wpt_local, current_wpt_local, obj_wpt_local = self.preprocess_imgs_to_pc(demo[img_idx],
                                                             current_gripper_pose,
                                                             action_gripper_pose,
                                                             current_step_idx, obj_pose)

        img = self.render(pc=pc, img_feat=img_feat)

        wpt_img = self.get_pt_loc_on_img(
            wpt_local.unsqueeze(0)
        )
        current_wpt_img = self.get_pt_loc_on_img(
            current_wpt_local.unsqueeze(0)
        )
        obj_wpt_img = self.get_pt_loc_on_img(
            obj_wpt_local.unsqueeze(0)
        )

        # for visualization
        if self.args.visualize_data:
            print('Note: files are saved for visualizing the keypoint data')
            np.save(f'img_{idx}.npy', img.cpu().numpy())

            action_trans = mvt_utils.generate_hm_from_pt(
                wpt_img.reshape(-1, 2),
                (self.img_size, self.img_size),
                sigma=self.gt_hm_sigma,
                thres_sigma_times=3,
            )
            action_trans = action_trans.view(1, self.num_view, self.img_size * self.img_size).transpose(1, 2).clone()
            np.save(f'action_trans_{idx}.npy', action_trans.cpu().numpy())

            current_trans = mvt_utils.generate_hm_from_pt(
                current_wpt_img.reshape(-1, 2),
                (self.img_size, self.img_size),
                sigma=self.gt_hm_sigma,
                thres_sigma_times=3,
            )
            current_trans = current_trans.view(1, self.num_view, self.img_size * self.img_size).transpose(1, 2).clone()
            np.save(f'current_trans_{idx}.npy', current_trans.cpu().numpy())

            obj_trans = mvt_utils.generate_hm_from_pt(
                obj_wpt_img.reshape(-1, 2),
                (self.img_size, self.img_size),
                sigma=self.gt_hm_sigma,
                thres_sigma_times=3,
            )
            obj_trans = obj_trans.view(-1, self.num_view, self.img_size * self.img_size).transpose(1, 2).clone()
            np.save(f'obj_trans_{idx}.npy', obj_trans.cpu().numpy())

        different_view_path = []
        for view in range(img.size(1)):
            img_path = os.path.join(current_episode_render_img_path, f'{idx}_{img_idx}_{config.VIEW_NAME[view]}_rgb.png')
            different_view_path.append(img_path)
            pil_image = self.to_pil(img[0, view, 3:6])
            pil_image.save(img_path)

        wpt_img_numpy = (torch.clip(wpt_img, 0, IMAGE_SIZE-1).cpu().numpy()[0, 0]).astype(int)
        current_wpt_img_numpy = (torch.clip(current_wpt_img, 0, IMAGE_SIZE-1).cpu().numpy()[0, 0]).astype(int)
        obj_img_numpy = (torch.clip(obj_wpt_img, 0, IMAGE_SIZE-1).cpu().numpy()[0]).astype(int)
        if current_step_idx == 0:
            last_step_lang_goal = None
        else:
            last_step_lang_goal = lang_instructions[current_step_idx-1]
        new_sample = keypoint_data(self.args, descs[0], whole_step_lang_instructions=lang_instructions,
                                   last_step_lang_goal=last_step_lang_goal,
                                   step_lang_goal=lang_instructions[current_step_idx],
                                   current_step_idx=current_step_idx, wpt_img_numpy=wpt_img_numpy,
                                   current_wpt_img_numpy=current_wpt_img_numpy,
                                   current_grip_open=demo[img_idx].gripper_open,
                                   obj_img_numpy=obj_img_numpy,
                                   obj_color=obj_color,
                                   different_view_path=different_view_path)
        return new_sample
    def prepare_rlbench_dataset(self):
        task_name = self.args.task_name
        if self.args.prepare_val:
            data_path = config.DATA_DIR + '/val/' + task_name + f'/variation{args.task_variation}/episodes'
            episode_num = len(os.listdir(data_path))
        else:
            data_path = config.DATA_DIR + '/train/' + task_name + f'/variation{args.task_variation}/episodes'
            episode_num = args.num_episodes
        print(f'start preparing data with {episode_num} episodes in {data_path}')

        output_data_path = dataset_name(config.DATA_DIR, args.task_name, args)
        render_img_path = output_data_path + 'episodes/'
        data_filename = output_data_path + f'keypoints.jsonl'
        print(f'rendered images and created training data will be stored at {output_data_path}')

        # data
        data = []

        if self.args.prepare_val:
            # create keypoints only validation set
            assert self.args.sampling_method == 2
            assert self.args.aug_num == 3
            # note that if you want to change the setting of creating the validation set,
            # you need to change the name of validation set in vlm_utils.py correspondingly.
            episodes_range = range(episode_num)
            print('make sure you prepare the data for creating the validation set')
        else:
            episodes_range = range(episode_num)

        for d_idx in episodes_range:
            demo = get_stored_demo(data_path=data_path, index=d_idx)

            # get language goal from disk
            varation_descs_pkl_file = os.path.join(
                data_path, EPISODE_FOLDER % d_idx, VARIATION_DESCRIPTIONS_PKL
            )
            with open(varation_descs_pkl_file, "rb") as f:
                descs = pickle.load(f)

            # extract keypoints
            episode_keypoints = keypoint_discovery(demo, task_name)
            print(f'Load episode {d_idx}:' + descs[0] + '.')
            print('Episode keypoints: ')
            print(episode_keypoints)

            current_episode_render_img_path = os.path.join(render_img_path, EPISODE_FOLDER % d_idx)
            if not os.path.exists(current_episode_render_img_path):
                os.makedirs(current_episode_render_img_path)

            num_time_steps = len(os.listdir(os.path.join(data_path, EPISODE_FOLDER % d_idx, 'front_rgb')))
            sample_idx = sampling_data_idx(args.sampling_method, num_time_steps, episode_keypoints, self.args.aug_num)

            # label multi-view images with corresponding keypoint positions
            for idx, img_idx in enumerate(sample_idx):
                if task_name == 'slide_block_to_color_target':
                    # for slide block to color target, there are two types of trajectories to solving the task,
                    # we use the same language plan for the two types.
                    lang_instructions = low_level_instruction(descs[0], task_name, self.args.lang_level,
                                                              5, self.args.lang_aug)
                else:
                    lang_instructions = low_level_instruction(descs[0], task_name, self.args.lang_level,
                                                              len(episode_keypoints), self.args.lang_aug)
                    if len(lang_instructions) != len(episode_keypoints):
                        raise ValueError('The number of keypoints and the number of sub-steps do not match!'
                                         ' Please double check the demos')
                # Add new key-value pair
                new_sample = self.prepare_single_data(idx, img_idx, episode_keypoints, demo,
                                                      current_episode_render_img_path, descs,
                                                      task_name, lang_instructions)
                data.append(new_sample)
                if len(data) == 1:
                    print('Example data:')
                    print(new_sample)

        # Write updated data back to the file
        with open(data_filename, "w") as f:
            for item in data:
                f.write(json.dumps(item) + "\n")

if __name__ == '__main__':
    # Create argument parser
    parser = argparse.ArgumentParser(description="args for preparing dataset")

    # Define two arguments
    parser.add_argument("--data_type", type=str, default='lang_keypoints',
                        choices=['multi_view_lang_plan','keypoints', 'lang_keypoints'])
    parser.add_argument("--task_name", type=str, default='stack_cups')
    parser.add_argument("--task_variation", type=int, default=0)
    parser.add_argument("--num_episodes", type=int, default=100)

    parser.add_argument("--lang_level", type=int, default=1)
    parser.add_argument("--cot", type=int, default=1)
    parser.add_argument("--sampling_method", type=int, default=4)
    parser.add_argument("--aug_num", type=int, default=0)
    parser.add_argument("--lang_aug", action='store_true', default=False)

    parser.add_argument("--prepare_val", action='store_true', default=False)
    parser.add_argument("--visualize_data", action='store_true', default=False)


    # Parse arguments
    args = parser.parse_args()
    keypointdata = KeypointData(args)
    keypointdata.prepare_rlbench_dataset()


