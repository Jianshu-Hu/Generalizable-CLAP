# modified according to https://github.com/NVlabs/RVT/blob/master/rvt/mvt/mvt_single.py
import torch
from torch import nn
import numpy as np
from einops import rearrange, repeat
import io
import re
import clip
from transformers import AutoModel, AutoTokenizer
import json
import argparse
from utils.mvt_utils import generate_hm_from_pt
from utils.vlm_utils import keypoint_data, low_level_instruction, extract_step_lang_keypoint, lang_plan_data
import sys
sys.path.append('finegrained_policy')
from attn import (
    PreNorm,
    Attention,
    cache_fn,
    DenseBlock,
    FeedForward,
    FixedPositionalEncoding,
    ConvexUpSample
)
import torchvision.transforms as transforms
from torch.amp import autocast
from swift.llm import (
    InferEngine, InferRequest, PtEngine, RequestConfig, get_template, load_dataset, load_image
)
from swift.utils import get_model_parameter_info, get_logger, seed_everything

from point_renderer.rvt_renderer import RVTBoxRenderer as BoxRenderer
from point_renderer.rvt_ops import select_feat_from_hm
from utils import mvt_utils
from encoder import ImageEncoder
global BoxRenderer
global select_feat_from_hm
from finegrained_policy.dataset import _clip_encode_text

class MVT(nn.Module):
    def __init__(
        self,
        depth,
        img_size,
        proprio_dim,
        lang_dim,
        lang_len,
        img_feat_dim,
        feat_dim,
        im_channels,
        attn_dim,
        attn_heads,
        attn_dim_head,
        activation,
        weight_tie_layers,
        attn_dropout,
        img_patch_size,
        xops,
        num_rot,
        pre_image_process,
        step_lang_type,
        rot_ver,
        debug,
        rank
    ):
        """MultiView Transformer

        :param depth: depth of the attention network
        :param img_size: number of pixels per side for rendering
        :param proprio_dim:
        :param lang_dim:
        :param lang_len:
        :param img_feat_dim:
        :param feat_dim:
        :param im_channels: intermediate channel size
        :param attn_dim:
        :param attn_heads:
        :param attn_dim_head:
        :param activation:
        :param weight_tie_layers:
        :param attn_dropout:
        :param img_patch_size: intial patch size
        :param wpt_img_aug: how much noise is added to the wpt_img while
            training, expressed as a percentage of the image size
        :param xops: whether to use xops or not
        :param num_rot: number of discrete rotations per axis

        :param pre_image_process: use a pretrained image encoder to preprocess the RGB images
            from different views
        :param step_lang_type: choose the type of lang instruction
        :param rot_ver: the way of getting feat for predicting orientation
        :param rank: cuda device
        """

        super().__init__()
        self.depth = depth
        self.img_feat_dim = img_feat_dim
        self.img_size = img_size
        self.proprio_dim = proprio_dim
        self.lang_dim = lang_dim
        self.lang_len = lang_len
        self.im_channels = im_channels
        self.img_patch_size = img_patch_size
        self.num_rot = num_rot
        self.pre_image_process = pre_image_process
        self.step_lang_type = step_lang_type
        self.rot_ver = rot_ver

        self.img_aug_2 = 0.05
        self.st_wpt_loc_aug = 0.05
        self.st_sca = 4
        self.wpt_img_aug = 0.

        print(f"MVT Vars: {vars(self)}")

        self.renderer = BoxRenderer(
            device=f"cuda:{rank}",
            img_size=(img_size, img_size),
            three_views=True,
            with_depth=True,
        )

        self.num_img = self.renderer.num_img

        # patchified input dimensions
        spatial_size = img_size // self.img_patch_size  # 128 / 8 = 16

        # add proprio
        # 64 img features + 64 proprio features
        self.input_dim_before_seq = self.im_channels * 2

        # add language
        # learnable positional encoding
        self.lang_emb_dim , self.lang_max_seq_len = lang_dim, lang_len

        num_pe_token = spatial_size**2 * self.num_img
        self.pos_encoding = nn.Parameter(
            torch.randn(
                1,
                num_pe_token,
                self.input_dim_before_seq,
            )
        )

        # img feat (3) + depth (1) + corr (3) + pixel loc (3)
        self.inp_img_feat_dim = self.img_feat_dim + 3 + 3 + 1
        self.pixel_loc = torch.zeros(
            (self.num_img, 3, self.img_size, self.img_size)
        )
        self.pixel_loc[:, 0, :, :] = (
            torch.linspace(-1, 1, self.num_img).unsqueeze(-1).unsqueeze(-1)
        )
        self.pixel_loc[:, 1, :, :] = (
            torch.linspace(-1, 1, self.img_size).unsqueeze(0).unsqueeze(-1)
        )
        self.pixel_loc[:, 2, :, :] = (
            torch.linspace(-1, 1, self.img_size).unsqueeze(0).unsqueeze(0)
        )

        self.image_encoder = ImageEncoder(pre_image_process, self.inp_img_feat_dim, activation,
                                          im_channels, img_patch_size, device=f'cuda:{rank}')

        if self.step_lang_type > 0:
            # use the low-level language instruction
            print('------------')
            print(f'use per-step language instruction to help improve the generalization across tasks,'
                  f' and use type {self.step_lang_type}.')
            print('------------')

        # proprio preprocessing encoder
        self.proprio_preprocess = DenseBlock(
            self.proprio_dim,
            self.im_channels,
            norm="group",
            activation=activation,
        )

        # lang preprocess
        self.lang_preprocess = DenseBlock(
            self.lang_emb_dim,
            self.im_channels * 2,
            norm="group",
            activation=activation,
        )

        self.fc_bef_attn = DenseBlock(
            self.input_dim_before_seq,
            attn_dim,
            norm=None,
            activation=None,
        )
        self.fc_aft_attn = DenseBlock(
            attn_dim,
            self.input_dim_before_seq,
            norm=None,
            activation=None,
        )
        if self.rot_ver in {1, 2}:
            self.rot_fc_aft_attn = DenseBlock(
                attn_dim,
                self.input_dim_before_seq,
                norm=None,
                activation=None,
            )

        get_attn_attn = lambda: PreNorm(
            attn_dim,
            Attention(
                attn_dim,
                heads=attn_heads,
                dim_head=attn_dim_head,
                dropout=attn_dropout,
                use_fast=xops,
            ),
        )
        get_attn_ff = lambda: PreNorm(attn_dim, FeedForward(attn_dim))
        get_attn_attn, get_attn_ff = map(cache_fn, (get_attn_attn, get_attn_ff))
        # self-attention layers
        self.layers = nn.ModuleList([])
        cache_args = {"_cache": weight_tie_layers}
        attn_depth = depth

        for _ in range(attn_depth):
            self.layers.append(
                nn.ModuleList([get_attn_attn(**cache_args), get_attn_ff(**cache_args)])
            )

        self.rot_attn_layers = nn.ModuleList([])
        if self.rot_ver > 0:
            # additional attention layer for orientation.
            for _ in range(int(attn_depth/2)):
                self.rot_attn_layers.append(
                    nn.ModuleList([get_attn_attn(**cache_args), get_attn_ff(**cache_args)])
                )

        self.up0 = ConvexUpSample(
            in_dim=self.input_dim_before_seq,
            out_dim=1,
            up_ratio=self.img_patch_size,
        )

        self.to_pil = transforms.ToPILImage()

        feat_fc_dim = 0
        feat_fc_dim += self.input_dim_before_seq + self.input_dim_before_seq

        def get_feat_fc(
            _feat_in_size,
            _feat_out_size,
            _feat_fc_dim=feat_fc_dim,
        ):
            """
            _feat_in_size: input feature size
            _feat_out_size: output feature size
            _feat_fc_dim: hidden feature size
            """
            layers = [
                nn.Linear(_feat_in_size, _feat_fc_dim),
                nn.ReLU(),
                nn.Linear(_feat_fc_dim, _feat_fc_dim // 2),
                nn.ReLU(),
                nn.Linear(_feat_fc_dim // 2, _feat_out_size),
            ]
            feat_fc = nn.Sequential(*layers)
            return feat_fc

        feat_out_size = feat_dim

        assert self.num_rot * 3 <= feat_out_size
        feat_out_size_ex_rot = feat_out_size - (self.num_rot * 3)
        if feat_out_size_ex_rot > 0:
            self.feat_fc_ex_rot = get_feat_fc(
                self.num_img * feat_fc_dim, feat_out_size_ex_rot
            )

        self.feat_fc_init_bn = nn.BatchNorm1d(self.num_img * feat_fc_dim)
        self.feat_fc_pe = FixedPositionalEncoding(
            self.num_img * feat_fc_dim, feat_scale_factor=1
        )
        self.feat_fc_x = get_feat_fc(self.num_img * feat_fc_dim, self.num_rot)
        self.feat_fc_y = get_feat_fc(self.num_img * feat_fc_dim, self.num_rot)
        self.feat_fc_z = get_feat_fc(self.num_img * feat_fc_dim, self.num_rot)

        self.debug = debug
        self._device = f'cuda:{rank}'

    def prepare_models(self, multi_view_lang_model_ckpt, keypoint_model_ckpt):
        # load the models necessary for evaluation
        logger = get_logger()
        self.max_new_tokens = 1024
        self.temperature = 0
        self.stream = True
        self.repetition_penalty = 1.0

        self.siglip_tokenizer = AutoTokenizer.from_pretrained("google/siglip-so400m-patch14-224")
        self.siglip_text_model = AutoModel.from_pretrained("google/siglip-so400m-patch14-224").text_model
        self.siglip_text_model = self.siglip_text_model.to(self._device)
        self.siglip_text_model.eval()
        '''
        load multi-view language planner
        '''
        if multi_view_lang_model_ckpt is not None:
            multi_view_lang_model_ckpt_dir, _ = multi_view_lang_model_ckpt.split('/')
            with open('saved_ckpts/' + multi_view_lang_model_ckpt_dir + '/local_args.json', 'r') as f:
                lang_args = json.load(f)
                self.lang_args = argparse.Namespace(**lang_args)

            lang_model_checkpoint = 'saved_ckpts/' + multi_view_lang_model_ckpt
            lang_model_id_or_path = 'Qwen/Qwen2.5-VL-3B-Instruct'

            # Get model and template, and load LoRA weights.
            self.lang_engine = PtEngine(lang_model_id_or_path, adapters=[lang_model_checkpoint])
            model_parameter_info = get_model_parameter_info(self.lang_engine.model)
            logger.info(f'model_parameter_info: {model_parameter_info}')
        else:
            self.lang_engine = None
        '''
        load keypoint predictor
        '''
        # model
        keypoint_model_ckpt_dir, _ = keypoint_model_ckpt.split('/')
        with open('saved_ckpts/' + keypoint_model_ckpt_dir + '/local_args.json', 'r') as f:
            keypoint_args = json.load(f)
            self.keypoint_args = argparse.Namespace(**keypoint_args)
        keypoint_model_checkpoint = 'saved_ckpts/' + keypoint_model_ckpt
        keypoint_model_id_or_path = 'Qwen/Qwen2.5-VL-3B-Instruct'

        # Get model and template, and load LoRA weights.
        self.keypoint_engine = PtEngine(keypoint_model_id_or_path, adapters=[keypoint_model_checkpoint])
        model_parameter_info = get_model_parameter_info(self.keypoint_engine.model)
        logger.info(f'model_parameter_info: {model_parameter_info}')

        # remember to reset these for a new task in agent.act()
        self.last_step_lang_goal = None
        self.whole_step_lang_instructions = None
        self.sub_lang_goal = None

    def verify_inp(
        self,
        pc,
        img_feat,
        proprio,
        lang_emb,
        img_aug,
        wpt_local,
        rot_x_y,
        val,
    ):
        bs = len(pc)
        assert bs == len(img_feat)

        if (not self.training) or val:
            # no img_aug when not training
            assert img_aug == 0
            assert rot_x_y is None, f"rot_x_y={rot_x_y}"

        if self.training and (not val):
            assert (not wpt_local is None)

            assert rot_x_y.shape == (bs, 2), f"rot_x_y.shape={rot_x_y.shape}"
            assert (rot_x_y >= 0).all() and (
                rot_x_y < self.num_rot
            ).all(), f"rot_x_y={rot_x_y}"

        for _pc, _img_feat in zip(pc, img_feat):
            np, x1 = _pc.shape
            np2, x2 = _img_feat.shape

            assert np == np2
            assert x1 == 3
            assert x2 == self.img_feat_dim


        bs3, x3 = proprio.shape
        assert bs == bs3
        assert (
            x3 == self.proprio_dim
        ), "Does not support proprio of shape {proprio.shape}"

        bs4, x4, x5 = lang_emb.shape
        assert bs == bs4
        assert (
            x4 == self.lang_max_seq_len
        ), "Does not support lang_emb of shape {lang_emb.shape}"
        assert (
            x5 == self.lang_emb_dim
        ), "Does not support lang_emb of shape {lang_emb.shape}"

        if not (wpt_local is None):
            bs5, x6 = wpt_local.shape
            assert bs == bs5
            assert x6 == 3, "Does not support wpt_local of shape {wpt_local.shape}"

        if self.training:
            assert (not wpt_local is None)

    # from 3D point position to position on the image
    def get_pt_loc_on_img(self, pt, dyn_cam_info):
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

    # from heatmap to the 3D position
    def get_wpt(self, trans, dyn_cam_info):
        """
        Estimate the q-values given output from mvt
        :param out: output from mvt
        """
        nc = self.num_img
        h = w = self.img_size
        bs = trans.shape[0]

        q_trans = trans.view(bs, nc, h * w)
        hm = torch.nn.functional.softmax(q_trans, 2)
        hm = hm.view(bs, nc, h, w)

        if dyn_cam_info is None:
            dyn_cam_info_itr = (None,) * bs
        else:
            dyn_cam_info_itr = dyn_cam_info

        pred_wpt = [
            self.renderer.get_max_3d_frm_hm_cube(
                hm[i : i + 1],
                fix_cam=True,
                dyn_cam_info=dyn_cam_info_itr[i : i + 1]
                if not (dyn_cam_info_itr[i] is None)
                else None,
            )
            for i in range(bs)
        ]
        pred_wpt = torch.cat(pred_wpt, 0)
        pred_wpt = pred_wpt.squeeze(1)

        return pred_wpt

    def infer_stream(self, img, lang_goal, step_lang_goal, step_tokens_embs, current_wpt_img_numpy, task_name):
        attempt_num = 0
        while attempt_num < 5:
            # img (tensor [1, 3, 10, h, w])
            img_size = img.size(3)
            all_view_image_bytes = []
            for view in range(img.size(1)):
                pil_image = self.to_pil(img[0, view, 3:6])
                image_bytes_io = io.BytesIO()
                pil_image.save(image_bytes_io, format="PNG")  # PNG or JPEG
                image_bytes = image_bytes_io.getvalue()
                all_view_image_bytes.append(image_bytes)

            # predict the step lang goal and keypoint:
            # 1. using two separated models to predict step and keypoints
            # 2. using one single model to predict both the step lang goal and keypoints
            if self.lang_engine is not None:
                # use the lang goal and multi-view language planner to decompose the lang goal into step_lang_goal
                assert lang_goal is not None
                assert self.lang_args.data_type == 'multi_view_lang_plan'

                single_data = keypoint_data(self.lang_args, lang_goal, img_bytes_list=all_view_image_bytes, inference=True)

                infer_request = InferRequest(**single_data)

                request_config = RequestConfig(max_tokens=self.max_new_tokens, temperature=self.temperature,
                                               stream=self.stream)
                gen_list = self.lang_engine.infer([infer_request], request_config)
                response = ''
                for resp in gen_list[0]:
                    if resp is None:
                        continue
                    delta = resp.choices[0].delta.content
                    response += delta
                    # print(delta, end='', flush=True)
                print(response)
                step_lang_goal = response

            if self.keypoint_args.data_type == 'lang_keypoints' and self.keypoint_args.cot in {4, 5, 6, 7, 9, 10, 11}:
                # predict the whole lang plan first
                if self.last_step_lang_goal is None:
                    content = f"Currently, the robot arm is at the initial position."
                else:
                    content = f"The last executed step instruction is {self.last_step_lang_goal}"
                # Only query for language plan at the beginning of a trajectory or at the end of current language plan.
                # This helps reduce the inference time during evaluation.
                query_for_language_plan = False
                if self.whole_step_lang_instructions is None:
                    query_for_language_plan = True
                else:
                    steps = re.findall(r'\d+\.\s*(.*?)(?=\n|$)', self.whole_step_lang_instructions, flags=re.DOTALL)
                    if self.last_step_lang_goal == steps[-1]:
                        query_for_language_plan = True
                if query_for_language_plan:
                    content += f" What are the steps of a robot arm {lang_goal}?"
                    data = {"messages": [
                        {"role": "user",
                         "content": content}]
                    }

                    infer_request = InferRequest(**data)

                    request_config = RequestConfig(max_tokens=self.max_new_tokens,
                                                   temperature=self.temperature,
                                                   stream=self.stream)
                    gen_list = self.keypoint_engine.infer([infer_request], request_config)
                    response = ''
                    for resp in gen_list[0]:
                        if resp is None:
                            continue
                        delta = resp.choices[0].delta.content
                        response += delta
                    self.whole_step_lang_instructions = response

                    match = re.search(r"Here are the \d+ steps to (.*):", response)
                    self.sub_lang_goal = match.group(1)
                    if self.debug:
                        print(self.whole_step_lang_instructions)
                        print('sub-task lang goal:', self.sub_lang_goal)

            single_data = keypoint_data(self.keypoint_args, self.sub_lang_goal,
                                        whole_step_lang_instructions=self.whole_step_lang_instructions,
                                        step_lang_goal=step_lang_goal,
                                        last_step_lang_goal=self.last_step_lang_goal,
                                        img_bytes_list=all_view_image_bytes,
                                        current_wpt_img_numpy=current_wpt_img_numpy, inference=True)

            infer_request = InferRequest(**single_data)

            request_config = RequestConfig(max_tokens=self.max_new_tokens, temperature=self.temperature+0.1*attempt_num,
                                           stream=self.stream,
                                           repetition_penalty=self.repetition_penalty+0.1*attempt_num)
            gen_list = self.keypoint_engine.infer([infer_request], request_config)
            response = ''
            for resp in gen_list[0]:
                if resp is None:
                    continue
                delta = resp.choices[0].delta.content
                response += delta
                # print(delta, end='', flush=True)
            # print(f'response: {response}')
            step_lang_goal, numbers = extract_step_lang_keypoint(self.keypoint_args, response)
            if self.debug:
                print(f'response: {response}')
                print(f'step lang goal: {step_lang_goal}')
                print(f'keypoints: {numbers}')

            if len(numbers) != 6:
                print(f'language plan:')
                print(self.whole_step_lang_instructions)
                print(f'response: {response}')
                print(f'step lang goal: {step_lang_goal}')
                print(f'keypoints: {numbers}')
                attempt_num += 1
                print('try to infer again')
                if attempt_num == 5:
                    raise ValueError('unexpected response!')
            else:
                # Reshape into (N, 2) array
                coordinates = np.array(numbers).reshape(-1, 2)
                break
        # print(f'predicted pixel positions: {coordinates}')
        action_trans = generate_hm_from_pt(
            torch.from_numpy(coordinates).to(img.device),
            (img_size, img_size),
            sigma=0.5,
            thres_sigma_times=3,
        )

        if step_lang_goal is not None and step_tokens_embs is None:
            with torch.no_grad():
                step_desc_tokens = self.siglip_tokenizer([step_lang_goal],
                                                         padding='max_length', max_length=16, truncation=True,
                                                         return_tensors='pt')
                step_desc_tokens_tensor = step_desc_tokens.to(self._device)
                step_desc_outputs = self.siglip_text_model(**step_desc_tokens_tensor)
                step_tokens_embs = step_desc_outputs.last_hidden_state.float()

        self.last_step_lang_goal = step_lang_goal
        return action_trans.unsqueeze(0), step_lang_goal, step_tokens_embs

    def forward(
        self,
        pc,
        img_feat,
        proprio=None,
        lang_emb=None,
        step_tokens_embs=None,
        step_lang_goal=None,
        lang_goal=None,
        current_wpt_img_numpy=None,
        img_aug=0,
        wpt_local=None,
        rot_x_y=None,
        val=False,
        task_name=None,
        **kwargs,
    ):
        """
        :param pc: list of tensors, each tensor of shape (num_points, 3)
        :param img_feat: list tensors, each tensor of shape
            (bs, num_points, img_feat_dim)
        :param proprio: tensor of shape (bs, priprio_dim)
        :param lang_emb: tensor of shape (bs, lang_len, lang_dim)
        :param lang_goal: (bs, 1), language goal
        :param step_tokens_embs: tensor of shape (bs, lang_len, lang_dim)
        :param step_lang_goal: (bs, 1), step language goal
        :param img_aug: (float) magnitude of augmentation in rgb image
        :param wpt_local: gt location of the wpt in 3D, tensor of shape
            (bs, 3)
        :param rot_x_y: (bs, 2) rotation in x and y direction
        """
        self.verify_inp(
            pc=pc,
            img_feat=img_feat,
            proprio=proprio,
            lang_emb=lang_emb,
            img_aug=img_aug,
            wpt_local=wpt_local,
            rot_x_y=rot_x_y,
            val=val
        )

        img, out, wpt_local2, step_lang_goal, step_tokens_embs =\
            self.forward_stage_1(pc, img_feat, img_aug, wpt_local, lang_goal,
                                 step_lang_goal, step_tokens_embs, current_wpt_img_numpy, task_name)

        out_mvt2 =  self.forward_stage_2(img=img,
                    proprio=proprio,
                    lang_emb=lang_emb,
                    step_tokens_embs=step_tokens_embs,
                    step_lang_goal=step_lang_goal,
                    lang_goal=lang_goal,
                    wpt_local=wpt_local2,
                    rot_x_y=rot_x_y,
                    val=val,
                    **kwargs)

        out.update(out_mvt2)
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
        return out

    def forward_stage_1(self, pc, img_feat, img_aug, wpt_local, lang_goal,
                        step_lang_goal, step_tokens_embs, current_wpt_img_numpy, task_name):
        out = {}
        with ((torch.no_grad())):
            if self.training and (self.img_aug_2 != 0):
                for x in img_feat:
                    stdv = self.img_aug_2 * torch.rand(1, device=x.device)
                    # values in [-stdv, stdv]
                    noise = stdv * ((2 * torch.rand(*x.shape, device=x.device)) - 1)
                    x = x + noise
            img = self.render(
                pc=pc,
                img_feat=img_feat,
                img_aug=img_aug,
                dyn_cam_info=None,
            )
            if self.debug:
                if not hasattr(self, 'counter'):
                    self.counter = 0
                else:
                    self.counter += 1
                np.save(f'img_stage_1_{self.counter}.npy', img.cpu().numpy()[:, :, 3:6])
                print(f'img stage 1 saved to to img_stage_1_{self.counter}.npy')

            if self.training:
                # noise is added so that the wpt_local2 is not exactly at
                # the center of the pc
                wpt_local_stage_one_noisy = mvt_utils.add_uni_noi(
                    wpt_local.clone().detach(), 2 * self.st_wpt_loc_aug
                )
                pc, rev_trans = mvt_utils.trans_pc(
                    pc, loc=wpt_local_stage_one_noisy, sca=self.st_sca
                )

                wpt_local2, _ = mvt_utils.trans_pc(
                    wpt_local, loc=wpt_local_stage_one_noisy, sca=self.st_sca
                )

            else:
                # For evaluation, use the keypoint predictor to predict the keypoint in first stage
                trans, step_lang_goal, step_tokens_embs = self.infer_stream(img,
                                                lang_goal, step_lang_goal, step_tokens_embs,
                                                current_wpt_img_numpy, task_name)

                if self.debug:
                    np.save(f'first_stage_keypoint_{self.counter}.npy', trans.cpu().numpy())
                    print(f'first stage keypoint saved to to first_stage_keypoint_{self.counter}.npy')
                # bs, 3
                wpt_local = self.get_wpt(
                    trans,
                    dyn_cam_info=None,
                )
                # bad name!
                wpt_local_stage_one_noisy = wpt_local

                pc, rev_trans = mvt_utils.trans_pc(
                    pc, loc=wpt_local, sca=self.st_sca
                )

                # must pass None to mvt2 while in eval
                wpt_local2 = None

            img = self.render(
                pc=pc,
                img_feat=img_feat,
                img_aug=img_aug,
                dyn_cam_info=None,
            )
            if self.debug:
                np.save(f'img_stage_2_{self.counter}.npy', img.cpu().numpy()[:, :, 3:6])
                print(f'img stage 2 saved to to img_stage_2_{self.counter}.npy')

        out["wpt_local1"] = wpt_local_stage_one_noisy
        out["rev_trans"] = rev_trans
        return img, out, wpt_local2, step_lang_goal, step_tokens_embs

    def forward_stage_2(self,
            img,
            proprio=None,
            lang_emb=None,
            step_tokens_embs=None,
            step_lang_goal=None,
            lang_goal=None,
            wpt_local=None,
            rot_x_y=None,
            val=False,
            **kwargs,
    ):

        bs, num_img, img_feat_dim, h, w = img.shape
        num_pat_img = h // self.img_patch_size
        assert num_img == self.num_img
        assert img_feat_dim == self.inp_img_feat_dim
        assert h == w == self.img_size
        if isinstance(lang_goal, str):
            lang_goal = np.array([[lang_goal]])

        # (bs * num_img, im_channels, h, w)
        d0 = img.view(bs * num_img, img_feat_dim, h, w)
        ins = self.image_encoder(d0, bs, num_img, num_pat_img)

        # concat proprio
        _, _, _d, _h, _w = ins.shape
        p = self.proprio_preprocess(proprio)  # [B,4] -> [B,64]
        p = p.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1).repeat(1, 1, _d, _h, _w)
        ins = torch.cat([ins, p], dim=1)  # [B, 128, num_img, np, np]

        # channel last
        ins = rearrange(ins, "b d ... -> b ... d")  # [B, num_img, np, np, 128]

        # save original shape of input for layer
        ins_orig_shape = ins.shape

        # flatten patches into sequence
        ins = rearrange(ins, "b ... d -> b (...) d")  # [B, num_img * np * np, 128]

        # add learnable pos encoding
        # only added to image tokens
        ins += self.pos_encoding

        # append language features as sequence
        if self.step_lang_type >0:
            l = self.lang_preprocess(
                step_tokens_embs.view(bs * self.lang_max_seq_len, self.lang_emb_dim)
            )
        else:
            l = self.lang_preprocess(
                lang_emb.view(bs * self.lang_max_seq_len, self.lang_emb_dim)
            )
        l = l.view(bs, self.lang_max_seq_len, -1)
        num_lang_tok = l.shape[1]

        ins = torch.cat((l, ins), dim=1)  # [B, num_img * np * np + 77, 128]

        x = self.fc_bef_attn(ins)

        lx, imgx = x[:, :num_lang_tok], x[:, num_lang_tok:]

        # within image self attention
        imgx = imgx.reshape(bs * num_img, num_pat_img * num_pat_img, -1)
        for self_attn, self_ff in self.layers[: len(self.layers) // 2]:
            imgx = self_attn(imgx) + imgx
            imgx = self_ff(imgx) + imgx

        imgx = imgx.view(bs, num_img * num_pat_img * num_pat_img, -1)
        x = torch.cat((lx, imgx), dim=1)

        # cross attention
        if self.rot_ver == 0:
            for self_attn, self_ff in self.layers[len(self.layers) // 2 :]:
                x = self_attn(x) + x
                x = self_ff(x) + x
        elif self.rot_ver == 1:
            for self_attn, self_ff in self.layers[len(self.layers) // 2 :]:
                x = self_attn(x) + x
                x = self_ff(x) + x
            x_rot = x.clone()
            for self_attn, self_ff in self.rot_attn_layers:
                x_rot = self_attn(x_rot) + x_rot
                x_rot = self_ff(x_rot) + x_rot
        elif self.rot_ver == 2:
            x_rot = x.clone()
            for self_attn, self_ff in self.layers[len(self.layers) // 2 :]:
                x = self_attn(x) + x
                x = self_ff(x) + x
            for self_attn, self_ff in self.rot_attn_layers:
                x_rot = self_attn(x_rot) + x_rot
                x_rot = self_ff(x_rot) + x_rot

        # throwing away the language embeddings
        x = x[:, num_lang_tok:]
        x = self.fc_aft_attn(x)

        if self.rot_ver in {1, 2}:
            x_rot = x_rot[:, num_lang_tok:]
            x_rot = self.rot_fc_aft_attn(x_rot)

        # reshape back to original size
        x = x.view(bs, *ins_orig_shape[1:-1], x.shape[-1])  # [B, num_img, np, np, 128]
        x = rearrange(x, "b ... d -> b d ...")  # [B, 128, num_img, np, np]

        feat = []
        if self.rot_ver == 0:
            _feat = torch.max(torch.max(x, dim=-1)[0], dim=-1)[0]
        elif self.rot_ver in {1, 2}:
            x_rot = x_rot.view(bs, *ins_orig_shape[1:-1], x_rot.shape[-1])  # [B, num_img, np, np, 128]
            x_rot = rearrange(x_rot, "b ... d -> b d ...")  # [B, 128, num_img, np, np]
            _feat = torch.max(torch.max(x_rot, dim=-1)[0], dim=-1)[0]
        _feat = _feat.view(bs, -1)
        feat.append(_feat)


        x = (
            x.transpose(1, 2)
            .clone()
            .view(
                bs * self.num_img, self.input_dim_before_seq, num_pat_img, num_pat_img
            )
        )
        if self.rot_ver in {1, 2}:
            x_rot = (
                x_rot.transpose(1, 2)
                .clone()
                .view(
                    bs * self.num_img, self.input_dim_before_seq, num_pat_img, num_pat_img
                )
            )

        trans = self.up0(x)
        trans = trans.view(bs, self.num_img, h, w)

        # get wpt_local while testing
        if (not self.training) or val:
            wpt_local = self.get_wpt(
                trans.clone().detach(),
                dyn_cam_info=None,
            )

        # projection
        # (bs, 1, num_img, 2)
        wpt_img = self.get_pt_loc_on_img(
            wpt_local.unsqueeze(1),
            dyn_cam_info=None,
        )
        wpt_img = wpt_img.reshape(bs * self.num_img, 2)

        # add noise to wpt image while training
        if self.training and not val:
            wpt_img = mvt_utils.add_uni_noi(
                wpt_img, self.wpt_img_aug * self.img_size
            )
            wpt_img = torch.clamp(wpt_img, 0, self.img_size - 1)

        _wpt_img = wpt_img / self.img_patch_size
        if self.rot_ver == 0:
            _u = x
        elif self.rot_ver in {1, 2}:
            _u = x_rot
        assert (
            0 <= _wpt_img.min() and _wpt_img.max() <= x.shape[-1]
        ), print(_wpt_img, x.shape)

        _wpt_img = _wpt_img.unsqueeze(1)
        _feat = select_feat_from_hm(_wpt_img, _u)[0]
        _feat = _feat.view(bs, -1)

        feat.append(_feat)

        feat = torch.cat(feat, dim=-1)

        # features except rotation
        feat_ex_rot = self.feat_fc_ex_rot(feat)

        # batch normalized features for rotation
        feat_rot = self.feat_fc_init_bn(feat)
        feat_x = self.feat_fc_x(feat_rot)

        if self.training and not val:
            rot_x = rot_x_y[..., 0].view(bs, 1)
        else:
            # sample with argmax
            rot_x = feat_x.argmax(dim=1, keepdim=True)

        rot_x_pe = self.feat_fc_pe(rot_x)
        feat_y = self.feat_fc_y(feat_rot + rot_x_pe)

        if self.training and not val:
            rot_y = rot_x_y[..., 1].view(bs, 1)
        else:
            rot_y = feat_y.argmax(dim=1, keepdim=True)
        rot_y_pe = self.feat_fc_pe(rot_y)
        feat_z = self.feat_fc_z(feat_rot + rot_x_pe + rot_y_pe)
        out = {
            "feat_ex_rot": feat_ex_rot,
            "feat_x": feat_x,
            "feat_y": feat_y,
            "feat_z": feat_z,
        }

        out.update({"trans": trans})

        return out

    def render(self, pc, img_feat, img_aug, dyn_cam_info):
        with torch.no_grad():
            with autocast('cuda', enabled=False):
                if dyn_cam_info is None:
                    dyn_cam_info_itr = (None,) * len(pc)
                else:
                    dyn_cam_info_itr = dyn_cam_info

                img = []
                for _pc, _img_feat, _dyn_cam_info in zip(
                        pc, img_feat, dyn_cam_info_itr
                ):
                    # fix when the pc is empty
                    max_pc = 1.0 if len(_pc) == 0 else torch.max(torch.abs(_pc))
                    img.append(
                        self.renderer(
                            _pc,
                            torch.cat((_pc / max_pc, _img_feat), dim=-1),
                            fix_cam=True,
                            dyn_cam_info=(_dyn_cam_info,)
                            if not (_dyn_cam_info is None)
                            else None,
                        ).unsqueeze(0)
                    )

        img = torch.cat(img, 0)
        img = img.permute(0, 1, 4, 2, 3)

        # for visualization purposes
        # self.img = img[:, :, 3:].clone().detach()

        # image augmentation
        if img_aug != 0:
            stdv = img_aug * torch.rand(1, device=img.device)
            # values in [-stdv, stdv]
            noise = stdv * ((2 * torch.rand(*img.shape, device=img.device)) - 1)
            img = torch.clamp(img + noise, -1, 1)

        bs = img.shape[0]
        pixel_loc = self.pixel_loc.to(img.device)
        img = torch.cat(
            (img, pixel_loc.unsqueeze(0).repeat(bs, 1, 1, 1, 1)), dim=2
        )

        return img
