import bitsandbytes as bnb
import torch
from scipy.cluster.hierarchy import single
from transformers import AutoModel, AutoTokenizer
from torch.optim.lr_scheduler import CosineAnnealingLR
from libs.peract_colab.arm.optim.lamb import Lamb
import libs.peract_colab.arm.utils as arm_utils
from utils.lr_sched_utils import GradualWarmupScheduler
import numpy as np
import pprint
from torch.amp import autocast, GradScaler
import torch.nn as nn
import clip
from PIL import Image
import io
import json
from swift.llm import (
    InferEngine, InferRequest, PtEngine, RequestConfig, get_template, load_dataset, load_image
)
from torch.nn.parallel.distributed import DistributedDataParallel
from swift.utils import get_model_parameter_info, get_logger, seed_everything

import utils.peract_utils as peract_utils
import utils.rvt_utils as rvt_utils
import utils.mvt_utils as mvt_utils
from yarr.agents.agent import ActResult
from utils.vlm_utils import low_level_instruction
from finegrained_policy.dataset import _clip_encode_text

from utils.augmentation import (apply_se3_aug_con, normalize_quaternion, quaternion_to_discrete_euler,
                                discrete_euler_to_quaternion)
from log import manage_eval_log, manage_loss_log


class Agent:
    def __init__(self, rank, network, epochs, training_iterations, bs, lr, gradient_accumulation, debug):
        self._network = network
        self._device = f'cuda:{rank}'

        self._bnb = False
        self._lr = lr*bs*gradient_accumulation
        self._optimizer_type = "lamb"
        self._lambda_weight_l2 = 1e-4
        self._lr_cos_dec = True
        self._warmup_steps = 2000
        self._cos_dec_max_step = epochs * training_iterations
        self._optimizer = None
        self._lr_sched = None
        self.build_optimizer()

        self._transform_augmentation_xyz =  [0.125, 0.125, 0.125]
        self._transform_augmentation_rpy = [0.0, 0.0, 45.0]
        self.cameras = peract_utils.CAMERAS
        self.scene_bounds = peract_utils.SCENE_BOUNDS
        self.move_pc_in_bound = True
        self._place_with_mean = False
        self.img_aug = 0
        self.amp = True
        self.rot_x_y_aug = 2
        self.gt_hm_sigma = 1.5

        self._num_rotation_classes = 72
        self._rotation_resolution = 360 / self._num_rotation_classes

        self._cross_entropy_loss = nn.CrossEntropyLoss(reduction="none")

        self.scaler = GradScaler('cuda', enabled=self.amp)

        self.gradient_accumulation = gradient_accumulation

        self.debug = debug

        if isinstance(self._network, DistributedDataParallel):
            self._net_mod = self._network.module
        else:
            self._net_mod = self._network

        self.siglip_tokenizer = AutoTokenizer.from_pretrained("google/siglip-so400m-patch14-224")
        self.siglip_text_model = AutoModel.from_pretrained("google/siglip-so400m-patch14-224").text_model
        self.siglip_text_model = self.siglip_text_model.to(self._device)
        self.siglip_text_model.eval()

    def build_optimizer(self):
        if self._optimizer_type == "lamb":
            if self._bnb:
                print("Using 8-Bit Optimizer")
                self._optimizer = bnb.optim.LAMB(
                    filter(lambda p: p.requires_grad, self._network.parameters()),
                    lr=self._lr,
                    weight_decay=self._lambda_weight_l2,
                    betas=(0.9, 0.999),
                )
            else:
                # From: https://github.com/cybertronai/pytorch-lamb/blob/master/pytorch_lamb/lamb.py
                self._optimizer = Lamb(
                    filter(lambda p: p.requires_grad, self._network.parameters()),
                    lr=self._lr,
                    weight_decay=self._lambda_weight_l2,
                    betas=(0.9, 0.999),
                    adam=False,
                )
        elif self._optimizer_type == "adam":
            self._optimizer = torch.optim.Adam(
                filter(lambda p: p.requires_grad, self._network.parameters()),
                lr=self._lr,
                weight_decay=self._lambda_weight_l2,
            )
        else:
            raise Exception("Unknown optimizer")

        if self._lr_cos_dec:
            after_scheduler = CosineAnnealingLR(
                self._optimizer,
                T_max=self._cos_dec_max_step,
                eta_min=self._lr / 100,  # mininum lr
            )
        else:
            after_scheduler = None
        self._lr_sched = GradualWarmupScheduler(
            self._optimizer,
            multiplier=1,
            total_epoch=self._warmup_steps,
            after_scheduler=after_scheduler,
        )

    # get the prediction in the original coordinate
    def get_pred(
        self,
        out,
        rot_q,
        grip_q,
        collision_q,
        rev_trans,
        dyn_cam_info,
    ):
        wpt = self._net_mod.get_wpt(out['trans'], dyn_cam_info)
        # revert the trans of zooming in
        pred_wpt_local = out['rev_trans'](wpt)

        pred_wpt = []
        # revert the trans of placing the pc in a cube
        for _pred_wpt_local, _rev_trans in zip(pred_wpt_local, rev_trans):
            pred_wpt.append(_rev_trans(_pred_wpt_local))
        pred_wpt = torch.cat([x.unsqueeze(0) for x in pred_wpt])

        pred_rot = torch.cat(
            (
                rot_q[
                    :,
                    0 * self._num_rotation_classes : 1 * self._num_rotation_classes,
                ].argmax(1, keepdim=True),
                rot_q[
                    :,
                    1 * self._num_rotation_classes : 2 * self._num_rotation_classes,
                ].argmax(1, keepdim=True),
                rot_q[
                    :,
                    2 * self._num_rotation_classes : 3 * self._num_rotation_classes,
                ].argmax(1, keepdim=True),
            ),
            dim=-1,
        )
        pred_rot_quat = discrete_euler_to_quaternion(
            pred_rot.cpu(), self._rotation_resolution
        )
        pred_grip = grip_q.argmax(1, keepdim=True)
        pred_coll = collision_q.argmax(1, keepdim=True)

        return pred_wpt, pred_rot_quat, pred_grip, pred_coll

    # get the heatmap and other predictions from the output
    def get_q(self, out, dims, get_q_trans=True):
        """
        :param out: output of mvt
        :param dims: tensor dimensions (bs, nc, h, w)
        :return: tuple of trans_q, rot_q, grip_q and coll_q that is used for
            training and preduction
        """
        bs, nc, h, w = dims

        if get_q_trans:
            # (bs, h*w, nc)
            q_trans2 = out["trans"].view(bs, nc, h * w).transpose(1, 2)
        else:
            q_trans2 = None

        rot_q = torch.cat((out["feat_x"], out["feat_y"], out["feat_z"]),
                          dim=-1).view(bs, -1)
        grip_q = out["feat_ex_rot"].view(bs, -1)[:, :2]
        collision_q = out["feat_ex_rot"].view(bs, -1)[:, 2:]

        return q_trans2, rot_q, grip_q, collision_q

    # get the gt heat map for training
    @torch.no_grad()
    def get_action_trans(
        self,
        wpt_local,
        out,
        dyn_cam_info,
        dims,
    ):
        bs, nc, h, w = dims

        assert out['wpt_local1'].shape == (bs, 3)
        wpt_local = wpt_local.unsqueeze(1)
        _, _np, x = wpt_local.shape
        pt, _ = mvt_utils.trans_pc(wpt_local, loc=out["wpt_local1"], sca=self._net_mod.st_sca)
        pt = pt.view(bs, _np, 3)
        wpt_img2 = self._net_mod.get_pt_loc_on_img(
            pt, dyn_cam_info=dyn_cam_info
        )
        assert wpt_img2.shape[1] == 1

        # (bs, num_img, 2)
        wpt_img2 = wpt_img2.squeeze(1)

        action_trans = mvt_utils.generate_hm_from_pt(
            wpt_img2.reshape(-1, 2),
            (h, w),
            sigma=self.gt_hm_sigma,
            thres_sigma_times=3,
        )
        action_trans = action_trans.view(bs, nc, h * w).transpose(1, 2).clone()

        return action_trans


    '''
    update the model (mvt)
    '''
    def update(self,
        step: int,
        replay_sample: dict,
        eval_log: bool = False,
        reset_log: bool = False,
        val:bool = False,
        prioritized_update = False,
        prioritized_weight = None,
        all_tasks = None):
        assert replay_sample["rot_grip_action_indicies"].shape[1:] == (1, 4)
        assert replay_sample["ignore_collisions"].shape[1:] == (1, 1)
        assert replay_sample["gripper_pose"].shape[1:] == (1, 7)
        # assert replay_sample["lang_goal_embs"].shape[1:] == (1, 77, 512)
        assert replay_sample["low_dim_state"].shape[1:] == (
            1,
            self._net_mod.proprio_dim,
        )
        assert replay_sample["lang_goal"].shape[1:] == (1, 1)

        assert replay_sample["step_lang_goal"].shape[1:] == (1, 1)
        # assert replay_sample["step_tokens_embs"].shape[1:] == (1, 77, 512)

        '''
        Prepare the training data:
        1. get the point cloud
        2. process the rotation and gripper status
        '''
        # sample
        action_rot_grip = replay_sample["rot_grip_action_indicies"][
                          :, -1
                          ].int()  # (b, 4) of int
        action_ignore_collisions = replay_sample["ignore_collisions"][
                                   :, -1
                                   ].int()  # (b, 1) of int
        action_gripper_pose = replay_sample["gripper_pose"][:, -1]  # (b, 7)
        action_trans_con = action_gripper_pose[:, 0:3]  # (b, 3)
        # rotation in quaternion xyzw
        action_rot = action_gripper_pose[:, 3:7]  # (b, 4)
        action_grip = action_rot_grip[:, -1]  # (b,)
        lang_goal = replay_sample["lang_goal"][:, -1]  # (b, 1)
        tasks = replay_sample["tasks"]

        step_lang_goal = replay_sample["step_lang_goal"][:, -1]  # (b, 1)

        with torch.no_grad():
            desc_tokens = self.siglip_tokenizer(lang_goal.reshape(-1).tolist(),
                                padding='max_length', max_length=16, truncation=True, return_tensors='pt')
            desc_tokens_tensor = desc_tokens.to(self._device)
            desc_outputs = self.siglip_text_model(**desc_tokens_tensor)
            lang_goal_embs = desc_outputs.last_hidden_state.float()

            step_desc_tokens = self.siglip_tokenizer(step_lang_goal.reshape(-1).tolist(),
                                padding='max_length', max_length=16, truncation=True, return_tensors='pt')
            step_desc_tokens_tensor = step_desc_tokens.to(self._device)
            step_desc_outputs = self.siglip_text_model(**step_desc_tokens_tensor)
            step_tokens_embs = step_desc_outputs.last_hidden_state.float()


        proprio = arm_utils.stack_on_channel(replay_sample["low_dim_state"])  # (b, 4)
        return_out = {}

        obs, pcd = peract_utils._preprocess_inputs(replay_sample, self.cameras, proprio.device)

        with torch.no_grad():
            pc, img_feat = rvt_utils.get_pc_img_feat(
                obs,
                pcd,
            )

            # augment the point cloud
            if not val:
                action_trans_con, action_rot, pc = apply_se3_aug_con(
                    pcd=pc,
                    action_gripper_pose=action_gripper_pose,
                    bounds=torch.tensor(self.scene_bounds),
                    trans_aug_range=torch.tensor(self._transform_augmentation_xyz),
                    rot_aug_range=torch.tensor(self._transform_augmentation_rpy),
                )
                action_trans_con = torch.tensor(action_trans_con).to(pc.device)
                action_rot = torch.tensor(action_rot).to(pc.device)

            # TODO: vectorize
            action_rot = action_rot.cpu().numpy()
            for i, _action_rot in enumerate(action_rot):
                _action_rot = normalize_quaternion(_action_rot)
                if _action_rot[-1] < 0:
                    _action_rot = -_action_rot
                action_rot[i] = _action_rot

            pc, img_feat = rvt_utils.move_pc_in_bound(
                pc, img_feat, self.scene_bounds, no_op=not self.move_pc_in_bound
            )
            wpt = [x[:3] for x in action_trans_con]

            wpt_local = []
            rev_trans = []
            for _pc, _wpt in zip(pc, wpt):
                a, b = mvt_utils.place_pc_in_cube(
                    _pc,
                    _wpt,
                    with_mean_or_bounds=self._place_with_mean,
                    scene_bounds=None if self._place_with_mean else self.scene_bounds,
                )
                wpt_local.append(a.unsqueeze(0))
                rev_trans.append(b)

            wpt_local = torch.cat(wpt_local, dim=0)

            # TODO: Vectorize
            pc = [
                mvt_utils.place_pc_in_cube(
                    _pc,
                    with_mean_or_bounds=self._place_with_mean,
                    scene_bounds=None if self._place_with_mean else self.scene_bounds,
                )[0]
                for _pc in pc
            ]

            bs = len(pc)
            nc = self._net_mod.num_img
            h = w = self._net_mod.img_size

            dyn_cam_info = None

        with autocast('cuda', enabled=self.amp):
            (
                action_rot_x_one_hot,
                action_rot_y_one_hot,
                action_rot_z_one_hot,
                action_grip_one_hot,  # (bs, 2)
                action_collision_one_hot,  # (bs, 2)
            ) = self._get_one_hot_expert_actions(
                bs, action_rot, action_grip, action_ignore_collisions, device=self._device
            )

            rot_x_y = torch.cat(
                [
                    action_rot_x_one_hot.argmax(dim=-1, keepdim=True),
                    action_rot_y_one_hot.argmax(dim=-1, keepdim=True),
                ],
                dim=-1,
            )

            # add random interger between -rot_x_y_aug and rot_x_y_aug to rot_x_y
            rot_x_y += torch.randint(
                -self.rot_x_y_aug, self.rot_x_y_aug, size=rot_x_y.shape
            ).to(rot_x_y.device)
            rot_x_y %= self._num_rotation_classes

            # get the prediction
            # out contains these elements
            # out = {
            #     "wpt_local1": wpt_local_stage_one_noisy
            #     "rev_trans": rev_trans
            #     "trans": trans
            #     "feat_ex_rot": feat_ex_rot,
            #     "feat_x": feat_x,
            #     "feat_y": feat_y,
            #     "feat_z": feat_z,
            # }
            if val:
                with torch.no_grad():
                    out = self._network(
                        pc=pc,
                        img_feat=img_feat,
                        proprio=proprio,
                        lang_emb=lang_goal_embs,
                        lang_goal=lang_goal,
                        step_tokens_embs=step_tokens_embs,
                        step_lang_goal=step_lang_goal,
                        img_aug=self.img_aug,
                        wpt_local=wpt_local if self._network.training else None,
                        rot_x_y=None,
                        val=True
                    )
                    q_trans, rot_q, grip_q, collision_q = self.get_q(
                        out, dims=(bs, nc, h, w)
                    )

                    action_trans = self.get_action_trans(
                        wpt_local, out, dyn_cam_info, dims=(bs, nc, h, w)
                    )
            else:
                out = self._network(
                    pc=pc,
                    img_feat=img_feat,
                    proprio=proprio,
                    lang_emb=lang_goal_embs,
                    lang_goal=lang_goal,
                    step_tokens_embs=step_tokens_embs,
                    step_lang_goal=step_lang_goal,
                    img_aug=self.img_aug,
                    wpt_local=wpt_local if self._network.training else None,
                    rot_x_y=rot_x_y,
                    val=False
                )
                q_trans, rot_q, grip_q, collision_q = self.get_q(
                    out, dims=(bs, nc, h, w)
                )

                action_trans = self.get_action_trans(
                    wpt_local, out, dyn_cam_info, dims=(bs, nc, h, w)
                )

            if self.debug:
                if not hasattr(self, 'counter'):
                    self.counter = 0
                else:
                    self.counter += 1
                np.save(f'second_stage_target_trans_{self.counter}.npy', action_trans.cpu().numpy())
                print(f'second stage target trans saved to second_stage_target_trans_{self.counter}.npy')
            if prioritized_weight is not None:
                assigned_weight = torch.ones(len(tasks)).to(self._device)
                for idx, task in enumerate(tasks):
                    assigned_weight[idx] = prioritized_weight[all_tasks.index(task)]
                assigned_weight = assigned_weight.reshape(-1, 1)
                # use a task-related weight to update
                trans_loss = (self._cross_entropy_loss(q_trans, action_trans)*assigned_weight).mean()

                rot_loss_x = (self._cross_entropy_loss(
                    rot_q[
                    :,
                    0 * self._num_rotation_classes: 1 * self._num_rotation_classes,
                    ],
                    action_rot_x_one_hot.argmax(-1),
                )*assigned_weight).mean()

                rot_loss_y = (self._cross_entropy_loss(
                    rot_q[
                    :,
                    1 * self._num_rotation_classes: 2 * self._num_rotation_classes,
                    ],
                    action_rot_y_one_hot.argmax(-1),
                )*assigned_weight).mean()

                rot_loss_z = (self._cross_entropy_loss(
                    rot_q[
                    :,
                    2 * self._num_rotation_classes: 3 * self._num_rotation_classes,
                    ],
                    action_rot_z_one_hot.argmax(-1),
                )*assigned_weight).mean()

                grip_loss = (self._cross_entropy_loss(
                    grip_q,
                    action_grip_one_hot.argmax(-1),
                )*assigned_weight).mean()

                collision_loss = (self._cross_entropy_loss(
                    collision_q, action_collision_one_hot.argmax(-1)
                )*assigned_weight).mean()
            else:
                # cross-entropy loss
                trans_loss = self._cross_entropy_loss(q_trans, action_trans).mean()

                rot_loss_x = self._cross_entropy_loss(
                    rot_q[
                    :,
                    0 * self._num_rotation_classes: 1 * self._num_rotation_classes,
                    ],
                    action_rot_x_one_hot.argmax(-1),
                ).mean()

                rot_loss_y = self._cross_entropy_loss(
                    rot_q[
                    :,
                    1 * self._num_rotation_classes: 2 * self._num_rotation_classes,
                    ],
                    action_rot_y_one_hot.argmax(-1),
                ).mean()

                rot_loss_z = self._cross_entropy_loss(
                    rot_q[
                    :,
                    2 * self._num_rotation_classes: 3 * self._num_rotation_classes,
                    ],
                    action_rot_z_one_hot.argmax(-1),
                ).mean()

                grip_loss = self._cross_entropy_loss(
                    grip_q,
                    action_grip_one_hot.argmax(-1),
                ).mean()

                collision_loss = self._cross_entropy_loss(
                    collision_q, action_collision_one_hot.argmax(-1)
                ).mean()

            total_loss = (
                    trans_loss
                    + rot_loss_x
                    + rot_loss_y
                    + rot_loss_z
                    + grip_loss
                    + collision_loss
            )

            if not val:
                self.scaler.scale(total_loss).backward()
                if (step + 1) % self.gradient_accumulation == 0:
                    self.scaler.step(self._optimizer)
                    self.scaler.update()
                    self._lr_sched.step()
                    self._optimizer.zero_grad(set_to_none=True)
            loss_log = {
                "total_loss": total_loss.item(),
                "trans_loss": trans_loss.item(),
                "rot_loss_x": rot_loss_x.item(),
                "rot_loss_y": rot_loss_y.item(),
                "rot_loss_z": rot_loss_z.item(),
                "grip_loss": grip_loss.item(),
                "collision_loss": collision_loss.item(),
                "lr": self._optimizer.param_groups[0]["lr"],
            }
            if eval_log:
                if step % 1000 == 0:
                    pprint.pprint(loss_log)
            manage_loss_log(self, loss_log, reset_log=reset_log)
            return_out.update(loss_log)

        if eval_log or prioritized_update:
            with torch.no_grad():
                wpt = torch.cat([x.unsqueeze(0) for x in wpt])
                pred_wpt, pred_rot_quat, _, _ = self.get_pred(
                    out,
                    rot_q,
                    grip_q,
                    collision_q,
                    rev_trans,
                    dyn_cam_info=dyn_cam_info,
                )

                return_log = manage_eval_log(
                    self=self,
                    tasks=tasks,
                    wpt=wpt,
                    pred_wpt=pred_wpt,
                    action_rot=action_rot,
                    pred_rot_quat=pred_rot_quat,
                    action_grip_one_hot=action_grip_one_hot,
                    grip_q=grip_q,
                    action_collision_one_hot=action_collision_one_hot,
                    collision_q=collision_q,
                    reset_log=reset_log,
                )
                if eval_log:
                    if step % 1000 == 0:
                        mean_eval_log = {key: sum(val) / len(val) for key, val in return_log.items()}
                        pprint.pprint(mean_eval_log)

                return_out.update(return_log)

        return return_out

    def prepare_models(self, lang_model_ckpt, keypoint_model_ckpt):
        # load the models necessary for evaluation

        '''
        load language planner
        '''
        self.max_new_tokens = 1024
        self.temperature = 0
        self.stream = True
        # model
        if lang_model_ckpt is not None:
            lang_model_ckpt_dir, _ = lang_model_ckpt.split('/')
            with open('saved_ckpts/' + lang_model_ckpt_dir + '/local_args.json', 'r') as f:
                self.lang_args = json.load(f)
            if self.lang_args['data_type'] == 'multi_view_lang_plan':
                # the language planner is trained with multi-view images and should be loaded in mvt
                self.lang_engine = None
                self.multi_view_lang_model_ckpt = lang_model_ckpt
            else:
                lang_model_checkpoint = 'saved_ckpts/' + lang_model_ckpt
                lang_model_id_or_path = 'Qwen/Qwen2.5-VL-3B-Instruct'

                logger = get_logger()
                # Get model and template, and load LoRA weights.
                self.lang_engine = PtEngine(lang_model_id_or_path, adapters=[lang_model_checkpoint])
                model_parameter_info = get_model_parameter_info(self.lang_engine.model)
                logger.info(f'model_parameter_info: {model_parameter_info}')
                self.multi_view_lang_model_ckpt = None
        else:
            self.lang_engine = None
            self.multi_view_lang_model_ckpt = None
            print('lang_model_ckpt is None. Load models in mvt')

        self._net_mod.prepare_models(self.multi_view_lang_model_ckpt, keypoint_model_ckpt)

    def infer_stream(self, img, lang_goal):
        # img (numpy [3, h, w]) to byte
        pil_image = Image.fromarray(np.transpose(img, (1, 2, 0)))
        image_bytes_io = io.BytesIO()
        pil_image.save(image_bytes_io, format="PNG")  # PNG or JPEG
        image_bytes = image_bytes_io.getvalue()
        single_data = {'messages': [{'role': 'user',
                                     'content': '<image>What is the next step for solving the task: ' + lang_goal + '?'},
                                    {'role': 'assistant',
                                     'content': 'The arm stack the green cup onto the magenta cup.'}],
                       'images': [{'bytes': image_bytes,
                                   'path': None}]}

        infer_request = InferRequest(**single_data)

        request_config = RequestConfig(max_tokens=self.max_new_tokens, temperature=self.temperature, stream=self.stream)
        gen_list = self.lang_engine.infer([infer_request], request_config)
        response = ''
        for resp in gen_list[0]:
            if resp is None:
                continue
            delta = resp.choices[0].delta.content
            response += delta
            # print(delta, end='', flush=True)
        # print(response)
        return response

    @torch.no_grad()
    def act(self, step: int, observation: dict, lang_goal: str, deterministic: bool):
        with torch.no_grad():
            desc_tokens = self.siglip_tokenizer([lang_goal],
                                                padding='max_length', max_length=16, truncation=True, return_tensors='pt')
            desc_tokens_tensor = desc_tokens.to(self._device)
            desc_outputs = self.siglip_text_model(**desc_tokens_tensor)
            lang_goal_embs = desc_outputs.last_hidden_state.float()

        if self.debug:
            if not hasattr(self, 'counter'):
                self.counter = 0
            else:
                self.counter += 1
            np.save(f'original_front_{self.counter}.npy', observation['front_rgb'].cpu().numpy()[0, 0])
            print(f'original front rgb saved to to original_front_{self.counter}.npy')
            print('--------------------------------------------------------------------')
            print(f'current-step {step}: ')
        if self._net_mod.step_lang_type > 0 and self.lang_engine is not None:
            response= self.infer_stream(
                    img=observation['front_rgb'].cpu().numpy()[0, 0],
                    lang_goal=lang_goal)

            step_lang_goal = response

            with torch.no_grad():
                step_desc_tokens = self.siglip_tokenizer([step_lang_goal],
                                                    padding='max_length', max_length=16, truncation=True,
                                                    return_tensors='pt')
                step_desc_tokens_tensor = step_desc_tokens.to(self._device)
                step_desc_outputs = self.siglip_text_model(**step_desc_tokens_tensor)
                step_tokens_embs = step_desc_outputs.last_hidden_state.float()
        else:
            step_lang_goal = None
            step_tokens_embs = None

        proprio = arm_utils.stack_on_channel(observation["low_dim_state"])

        obs, pcd = peract_utils._preprocess_inputs(observation, self.cameras, proprio.device)
        pc, img_feat = rvt_utils.get_pc_img_feat(
            obs,
            pcd,
        )

        pc, img_feat = rvt_utils.move_pc_in_bound(
            pc, img_feat, self.scene_bounds, no_op=not self.move_pc_in_bound
        )

        if step == 0:
            current_wpt_img_numpy = None
            self._net_mod.last_step_lang_goal = None
            self._net_mod.whole_step_lang_instructions = None
            self._net_mod.sub_lang_goal = None
        else:
            current_wpt = [x[:3] for x in self.pred_wpt]
            current_wpt_local = []
            for _pc, _current_wpt in zip(pc, current_wpt):
                a, b = mvt_utils.place_pc_in_cube(
                    _pc,
                     _current_wpt,
                    with_mean_or_bounds=self._place_with_mean,
                    scene_bounds=None if self._place_with_mean else self.scene_bounds,
                )
                current_wpt_local.append(a.unsqueeze(0))

            current_wpt_local = torch.cat(current_wpt_local, axis=0)

            current_wpt_img = self._net_mod.get_pt_loc_on_img(
                current_wpt_local.unsqueeze(1), dyn_cam_info=None
            )
            current_wpt_img_numpy = (current_wpt_img.cpu().numpy()[0, 0]).astype(int)

        # TODO: Vectorize
        pc_new = []
        rev_trans = []
        for _pc in pc:
            a, b = mvt_utils.place_pc_in_cube(
                _pc,
                with_mean_or_bounds=self._place_with_mean,
                scene_bounds=None if self._place_with_mean else self.scene_bounds,
            )
            pc_new.append(a)
            rev_trans.append(b)
        pc = pc_new

        bs = len(pc)
        nc = self._net_mod.num_img
        h = w = self._net_mod.img_size
        dyn_cam_info = None


        out = self._network(
            pc=pc,
            img_feat=img_feat,
            proprio=proprio,
            lang_emb=lang_goal_embs,
            step_single_embs=None,
            step_tokens_embs=step_tokens_embs,
            step_lang_goal=step_lang_goal,
            lang_goal=lang_goal,
            current_wpt_img_numpy=current_wpt_img_numpy,
            img_aug=0,  # no img augmentation while acting
            task_name=self.task_name,
        )
        _, rot_q, grip_q, collision_q = self.get_q(out, dims=(bs, nc, h, w), get_q_trans=False)

        if self.debug:
            # visualize the eval results
            np.save(f'second_stage_keypoint_{self.counter}.npy', out['trans'].cpu().numpy())
            print(f'second stage keypoint saved to to second_stage_keypoint_{self.counter}.npy')
            eval_wpt = self._net_mod.get_wpt(out['trans'], dyn_cam_info)
            # revert the trans of zooming in
            # (bs, 3)
            eval_wpt_local = out['rev_trans'](eval_wpt)
            # (bs, 1, num_img, 2)
            eval_wpt_img = self._net_mod.get_pt_loc_on_img(
                eval_wpt_local.unsqueeze(1), dyn_cam_info=dyn_cam_info
            )
            print(eval_wpt_img)

            eval_action_trans = mvt_utils.generate_hm_from_pt(
                eval_wpt_img.squeeze(1).reshape(-1, 2),
                (h, w),
                sigma=self.gt_hm_sigma,
                thres_sigma_times=3,
            )
            np.save(f'final_keypoint_{self.counter}.npy', eval_action_trans.cpu().numpy())
            print(f'final keypoint saved to to final_keypoint_{self.counter}.npy')

        pred_wpt, pred_rot_quat, pred_grip, pred_coll = self.get_pred(
            out,
            rot_q,
            grip_q,
            collision_q,
            rev_trans,
            dyn_cam_info=dyn_cam_info,
        )
        self.pred_wpt = pred_wpt

        continuous_action = np.concatenate(
            (
                pred_wpt[0].cpu().numpy(),
                pred_rot_quat[0],
                pred_grip[0].cpu().numpy(),
                pred_coll[0].cpu().numpy(),
            )
        )
        return ActResult(continuous_action)

    # copied from RVT
    def _get_one_hot_expert_actions(
        self,
        batch_size,
        action_rot,
        action_grip,
        action_ignore_collisions,
        device,
    ):
        """_get_one_hot_expert_actions.

        :param batch_size: int
        :param action_rot: np.array of shape (bs, 4), quternion xyzw format
        :param action_grip: torch.tensor of shape (bs)
        :param action_ignore_collisions: torch.tensor of shape (bs)
        :param device:
        """
        bs = batch_size
        assert action_rot.shape == (bs, 4)
        assert action_grip.shape == (bs,), (action_grip, bs)

        action_rot_x_one_hot = torch.zeros((bs, self._num_rotation_classes), dtype=int, device=device)
        action_rot_y_one_hot = torch.zeros((bs, self._num_rotation_classes), dtype=int, device=device)
        action_rot_z_one_hot = torch.zeros((bs, self._num_rotation_classes), dtype=int, device=device)
        action_grip_one_hot = torch.zeros((bs, 2), dtype=int, device=device)
        action_collision_one_hot = torch.zeros((bs, 2), dtype=int, device=device)

        # fill one-hots
        for b in range(bs):
            gt_rot = action_rot[b]
            gt_rot = quaternion_to_discrete_euler(
                gt_rot, self._rotation_resolution
            )
            action_rot_x_one_hot[b, gt_rot[0]] = 1
            action_rot_y_one_hot[b, gt_rot[1]] = 1
            action_rot_z_one_hot[b, gt_rot[2]] = 1

            # grip
            gt_grip = action_grip[b]
            action_grip_one_hot[b, gt_grip] = 1

            # ignore collision
            gt_ignore_collisions = action_ignore_collisions[b, :]
            action_collision_one_hot[b, gt_ignore_collisions[0]] = 1

        return (
            action_rot_x_one_hot,
            action_rot_y_one_hot,
            action_rot_z_one_hot,
            action_grip_one_hot,
            action_collision_one_hot,
        )

    def reset(self):
        pass
    def train(self):
        self._network.train()

    def eval(self):
        self._network.eval()
