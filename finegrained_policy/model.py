# modified according to https://github.com/NVlabs/RVT/blob/master/rvt/mvt/mvt_single.py
import torch
from torch import nn
import timm

from attn import (
    Conv2DBlock,
    Conv2DUpsampleBlock,
    PreNorm,
    Attention,
    cache_fn,
    DenseBlock,
    FeedForward,
    FixedPositionalEncoding,
    ConvexUpSample
)

from point_renderer.rvt_renderer import RVTBoxRenderer as BoxRenderer
from point_renderer.rvt_ops import select_feat_from_hm
global BoxRenderer
global select_feat_from_hm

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

        print(f"MVT Vars: {vars(self)}")

        self.renderer = BoxRenderer(
            device="cuda:0",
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
        inp_img_feat_dim = self.img_feat_dim + 3 + 3 + 1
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

        if self.pre_image_process > 0:
            print('------------')
            print(f'use pretrained image encoder to preprocess the rgb images'
                  f' and use type {self.pre_image_process}.')
            print('------------')
            # load pretrained dinov2
            # self.pretrained_image_encoder = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14_reg')
            self.pretrained_image_encoder = torch.hub.load('pvr_ckpts/dinov2',
                                                           model='dinov2_vitb14_reg', source='local')
            self.pretrained_image_encoder.to('cuda')
            self.pretrained_image_encoder.eval()
            for param in self.pretrained_image_encoder.parameters():
                param.requires_grad = False
            # get emb dim
            with torch.no_grad():
                random_img = torch.randn(1, 3, 224, 224).to('cuda')
                output = self.pretrained_image_encoder.forward_features(random_img)
                feature = output['x_norm_patchtokens']
                img_emb_dim = feature.size(2)

            # use dinov2 for both rgb and depth
            if self.pre_image_process == 1:
                self.img_compress_fc = DenseBlock(
                    img_emb_dim*2,
                    int(self.im_channels),
                    norm="group",
                    activation=activation,
                )
                inp_img_feat_dim -= 4
                self.patchify = Conv2DBlock(
                    inp_img_feat_dim,
                    int(self.im_channels),
                    kernel_sizes=self.img_patch_size,
                    strides=self.img_patch_size,
                    norm="group",
                    activation=activation,
                    padding=0,
                )
            # use clip for rgb, dino for rgb and depth
            elif self.pre_image_process == 2:
                self.clip_model = timm.create_model("hf_hub:timm/vit_large_patch14_clip_224.openai", pretrained=True)
                self.clip_model.to('cuda')
                self.clip_model.eval()
                for param in self.clip_model.parameters():
                    param.requires_grad = False

                # get emb dim
                with torch.no_grad():
                    random_img = torch.randn(1, 3, 224, 224).to('cuda')
                    output = self.clip_model.forward_features(random_img)
                    clip_img_emb_dim = output.size(2)

                self.img_compress_fc = DenseBlock(
                    img_emb_dim * 2 + clip_img_emb_dim,
                    int(self.im_channels),
                    norm="group",
                    activation=activation,
                )
                inp_img_feat_dim -= 4
                self.patchify = Conv2DBlock(
                    inp_img_feat_dim,
                    int(self.im_channels),
                    kernel_sizes=self.img_patch_size,
                    strides=self.img_patch_size,
                    norm="group",
                    activation=activation,
                    padding=0,
                )
            # use clip for rgb, dino for depth.
            elif self.pre_image_process == 3:
                self.clip_model = timm.create_model("hf_hub:timm/vit_large_patch14_clip_224.openai", pretrained=True)
                self.clip_model.to('cuda')
                self.clip_model.eval()
                for param in self.clip_model.parameters():
                    param.requires_grad = False

                # get emb dim
                with torch.no_grad():
                    random_img = torch.randn(1, 3, 224, 224).to('cuda')
                    output = self.clip_model.forward_features(random_img)
                    clip_img_emb_dim = output.size(2)

                self.img_compress_fc = DenseBlock(
                    img_emb_dim + clip_img_emb_dim,
                    int(self.im_channels),
                    norm="group",
                    activation=activation,
                )
                inp_img_feat_dim -= 4
                self.patchify = Conv2DBlock(
                    inp_img_feat_dim,
                    int(self.im_channels),
                    kernel_sizes=self.img_patch_size,
                    strides=self.img_patch_size,
                    norm="group",
                    activation=activation,
                    padding=0,
                )
        else:
            self.patchify = Conv2DBlock(
                inp_img_feat_dim,
                self.im_channels,
                kernel_sizes=self.img_patch_size,
                strides=self.img_patch_size,
                norm="group",
                activation=activation,
                padding=0,
            )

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

        self.up0 = ConvexUpSample(
            in_dim=self.input_dim_before_seq,
            out_dim=1,
            up_ratio=self.img_patch_size,
        )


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
