import bitsandbytes as bnb
import torch
from torch.optim.lr_scheduler import CosineAnnealingLR
from peract_colab.arm.optim.lamb import Lamb
from utils.lr_sched_utils import GradualWarmupScheduler

class Agent():
    def __init__(self, network, epochs, training_iterations):
        self._network = network
        self._device = 'cuda:0'

        self._bnb = False
        self._lr = 1.25e-5
        self._optimizer_type = "lamb"
        self._lambda_weight_l2 = 1e-4
        self._lr_cos_dec = True
        self._warmup_steps = 2000
        self._cos_dec_max_step = epochs * training_iterations
        self.build_optimizer()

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
    def update(self,
        step: int,
        replay_sample: dict,
        backprop: bool = True,
        eval_log: bool = False,
        reset_log: bool = False,):
        # TODO: finish this part
        pass

    def train(self):
        self._network.train()

    def eval(self):
        self._network.eval()
