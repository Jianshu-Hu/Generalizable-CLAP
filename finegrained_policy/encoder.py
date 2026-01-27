from torch import nn
import torch
from attn import (
    Conv2DBlock,
    DenseBlock,
)
from transformers import AutoProcessor, AutoModel
import timm
from einops import rearrange, repeat
from torchvision import transforms

def make_dino_transform(resize_size: int = 224):
    resize = transforms.Resize((resize_size, resize_size), antialias=True)
    normalize = transforms.Normalize(
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
    )
    return transforms.Compose([resize, normalize])

def make_siglip_transform(resize_size: int = 224):
    resize = transforms.Resize((resize_size, resize_size), antialias=True)
    normalize = transforms.Normalize(
        mean=(0.5, 0.5, 0.5),
        std=(0.5, 0.5, 0.5),
    )
    return transforms.Compose([resize, normalize])

class ImageEncoder(nn.Module):
    def __init__(self, pre_image_process, inp_img_feat_dim, activation, im_channels, img_patch_size, device):
        super().__init__()
        self.pre_image_process = pre_image_process
        self.im_channels = im_channels
        self.img_patch_size = img_patch_size
        if self.pre_image_process > 0:
            print('------------')
            print(f'use pretrained image encoder to preprocess the rgb images'
                  f' and use type {self.pre_image_process}.')
            print('------------')
            # load pretrained dinov2
            # self.pretrained_image_encoder = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14_reg')
            self.dinov2_img_transform = make_dino_transform()
            self.pretrained_image_encoder = torch.hub.load('pvr_ckpts/dinov2',
                                                           model='dinov2_vitb14_reg', source='local')
            self.pretrained_image_encoder.to(device)
            self.pretrained_image_encoder.eval()
            for param in self.pretrained_image_encoder.parameters():
                param.requires_grad = False
            # get emb dim
            with torch.no_grad():
                random_img = torch.randn(1, 3, 224, 224).to(device)
                output = self.pretrained_image_encoder.forward_features(self.dinov2_img_transform(random_img))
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
            # use siglip for rgb, dino for depth
            elif self.pre_image_process == 2:
                self.siglip = AutoModel.from_pretrained("google/siglip-so400m-patch14-224").to(device)
                self.siglip_img_transform = make_siglip_transform()
                self.siglip.eval()
                for param in self.siglip.parameters():
                    param.requires_grad = False

                # get emb dim
                with torch.no_grad():
                    random_img = torch.randn(1, 3, 224, 224).to(device)
                    vision_outputs = self.siglip.vision_model(self.siglip_img_transform(random_img))
                    siglip_img_emb_dim = vision_outputs.last_hidden_state.size(2)

                self.img_compress_fc = DenseBlock(
                    img_emb_dim + siglip_img_emb_dim,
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
            # remove 3D positional embedding, only use siglip for rgb, dino for depth
            elif self.pre_image_process == 3:
                self.siglip = AutoModel.from_pretrained("google/siglip-so400m-patch14-224").to(device)
                self.siglip_img_transform = make_siglip_transform()
                self.siglip.eval()
                for param in self.siglip.parameters():
                    param.requires_grad = False

                # get emb dim
                with torch.no_grad():
                    random_img = torch.randn(1, 3, 224, 224).to(device)
                    vision_outputs = self.siglip.vision_model(self.siglip_img_transform(random_img))
                    siglip_img_emb_dim = vision_outputs.last_hidden_state.size(2)

                self.img_compress_fc = DenseBlock(
                    img_emb_dim + siglip_img_emb_dim,
                    int(self.im_channels),
                    norm="group",
                    activation=activation,
                )
            # remove 3D positional embedding and depth images, only use siglip for rgb
            elif self.pre_image_process == 4:
                self.siglip = AutoModel.from_pretrained("google/siglip-so400m-patch14-224").to(device)
                self.siglip_img_transform = make_siglip_transform()
                self.siglip.eval()
                for param in self.siglip.parameters():
                    param.requires_grad = False

                # get emb dim
                with torch.no_grad():
                    random_img = torch.randn(1, 3, 224, 224).to(device)
                    vision_outputs = self.siglip.vision_model(self.siglip_img_transform(random_img))
                    siglip_img_emb_dim = vision_outputs.last_hidden_state.size(2)

                self.img_compress_fc = DenseBlock(
                    siglip_img_emb_dim,
                    int(self.im_channels),
                    norm="group",
                    activation=activation,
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

    def forward(self, d0, bs, num_img, num_pat_img):
        if self.pre_image_process == 1:
            # process rgb and depth image with DINO, use other info as position embedding
            with torch.no_grad():
                # (bs * num_img, 3, h, w)
                rgb_views_image = self.dinov2_img_transform(d0[:, 3:6, :, :])
                # (bs * num_img, 3, h, w)
                depth_views_image = self.dinov2_img_transform(d0[:, 6:7, :, :].expand(-1, 3, -1, -1))
                # (bs * num_img, 6, h, w)
                pos_info = torch.cat((d0[:, 0:3, :, :], d0[:, 7:, :, :]), dim=1)

                # (bs * num_img, num_p*num_p, d)
                processed_image_patches = (self.pretrained_image_encoder.forward_features(
                    rgb_views_image))['x_norm_patchtokens']
                # (bs * num_img, num_p*num_p, d)
                processed_depth_patches = (self.pretrained_image_encoder.forward_features(
                    depth_views_image))['x_norm_patchtokens']
                # (bs * num_img * num_p * num_p, d)
                ins = rearrange(torch.cat((processed_image_patches, processed_depth_patches), dim=-1),
                                'b p d -> (b p) d')
            # (bs*num_img, im_channels, num_p, num_p)
            processed_pos_emb = self.patchify(pos_info)

            # (bs*num_img*num_p*num_p, im_channels)
            ins = self.img_compress_fc(ins)
            # (bs, im_channels, num_img, np, np)
            ins = rearrange(ins, '(b n p1 p2) d->b d n p1 p2', b=bs, n=num_img, p1=num_pat_img, p2=num_pat_img)

            # (bs, im_channels, num_img, np, np)
            processed_pos_emb = rearrange(processed_pos_emb, '(b n) d p1 p2->b d n p1 p2', b=bs, n=num_img)
            # (bs, im_channels, num_img, np, np)
            ins = ins+processed_pos_emb
        elif self.pre_image_process == 2:
            # process rgb with siglip, process depth image with DINO, use other info as position embedding
            with torch.no_grad():
                # (bs * num_img, 3, h, w)
                rgb_views_image = self.siglip_img_transform(d0[:, 3:6, :, :])
                # (bs * num_img, 3, h, w)
                depth_views_image = self.dinov2_img_transform(d0[:, 6:7, :, :].expand(-1, 3, -1, -1))
                # (bs * num_img, 6, h, w)
                pos_info = torch.cat((d0[:, 0:3, :, :], d0[:, 7:, :, :]), dim=1)

                vision_outputs = self.siglip.vision_model(rgb_views_image)
                # (bs * num_img, num_p*num_p, d)
                processed_image_patches = vision_outputs.last_hidden_state
                # (bs * num_img, num_p*num_p, d)
                processed_depth_patches = (self.pretrained_image_encoder.forward_features(
                    depth_views_image))['x_norm_patchtokens']

                # (bs * num_img * num_p * num_p, d)
                ins = rearrange(torch.cat((processed_image_patches, processed_depth_patches),
                                          dim=-1), 'b p d -> (b p) d')
            # (bs*num_img, im_channel/2, num_p, num_p)
            processed_pos_emb = self.patchify(pos_info)

            # (bs*num_img*num_p*num_p, im_channels)
            ins = self.img_compress_fc(ins)
            # (bs, im_channels, num_img, np, np)
            ins = rearrange(ins, '(b n p1 p2) d->b d n p1 p2', b=bs, n=num_img, p1=num_pat_img, p2=num_pat_img)

            # (bs, im_channels, num_img, np, np)
            processed_pos_emb = rearrange(processed_pos_emb, '(b n) d p1 p2->b d n p1 p2', b=bs, n=num_img)
            # (bs, im_channels, num_img, np, np)
            ins = ins+processed_pos_emb
        elif self.pre_image_process == 3:
            # process rgb with siglip, process depth image with DINO
            with torch.no_grad():
                # (bs * num_img, 3, h, w)
                rgb_views_image = self.siglip_img_transform(d0[:, 3:6, :, :])
                # (bs * num_img, 3, h, w)
                depth_views_image = self.dinov2_img_transform(d0[:, 6:7, :, :].expand(-1, 3, -1, -1))

                vision_outputs = self.siglip.vision_model(rgb_views_image)
                # (bs * num_img, num_p*num_p, d)
                processed_image_patches = vision_outputs.last_hidden_state
                # (bs * num_img, num_p*num_p, d)
                processed_depth_patches = (self.pretrained_image_encoder.forward_features(
                    depth_views_image))['x_norm_patchtokens']

                # (bs * num_img * num_p * num_p, d)
                ins = rearrange(torch.cat((processed_image_patches, processed_depth_patches),
                                          dim=-1), 'b p d -> (b p) d')

            # (bs*num_img*num_p*num_p, im_channels)
            ins = self.img_compress_fc(ins)
            # (bs, im_channels, num_img, np, np)
            ins = rearrange(ins, '(b n p1 p2) d->b d n p1 p2', b=bs, n=num_img, p1=num_pat_img, p2=num_pat_img)
        elif self.pre_image_process == 4:
            # process rgb with siglip
            with torch.no_grad():
                # (bs * num_img, 3, h, w)
                rgb_views_image = self.siglip_img_transform(d0[:, 3:6, :, :])

                vision_outputs = self.siglip.vision_model(rgb_views_image)
                # (bs * num_img, num_p*num_p, d)
                processed_image_patches = vision_outputs.last_hidden_state

                # (bs * num_img * num_p * num_p, d)
                ins = rearrange(processed_image_patches, 'b p d -> (b p) d')

            # (bs*num_img*num_p*num_p, im_channels)
            ins = self.img_compress_fc(ins)
            # (bs, im_channels, num_img, np, np)
            ins = rearrange(ins, '(b n p1 p2) d->b d n p1 p2', b=bs, n=num_img, p1=num_pat_img, p2=num_pat_img)
        else:
            # (bs * num_img, im_channels, h, w) ->
            # (bs * num_img, im_channels, h / img_patch_strid, w / img_patch_strid) patches
            ins = self.patchify(d0)
            # (bs, im_channels, num_img, h / img_patch_strid, w / img_patch_strid) patches
            ins = (
                ins.view(
                    bs,
                    num_img,
                    self.im_channels,
                    num_pat_img,
                    num_pat_img,
                )
                .transpose(1, 2)
                .clone()
            )

        return ins