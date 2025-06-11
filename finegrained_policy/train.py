# Train a policy to predict the fine-grained pos for the end-effector with local multi-view images
import yaml
import argparse
import os
from collections import defaultdict
from datetime import datetime
import sys
sys.path.append('.')
sys.path.append('libs')
import torch
import tqdm
from torch.nn.parallel import DistributedDataParallel as DDP
from swift.utils import seed_everything

from model import MVT
from agent import Agent
from log import print_eval_log, print_loss_log
from utils.rvt_utils import RLBENCH_TASKS, COLOSSEUM_RLBENCH_TASKS, GEMBENCH_TASKS
from dataset import get_dataset
import config

def get_tasks(tasks):
    parsed_tasks = tasks.split(",")
    if parsed_tasks[0] == "rlbench":
        tasks = RLBENCH_TASKS
    elif parsed_tasks[0] == "colosseum":
        tasks = COLOSSEUM_RLBENCH_TASKS
    elif parsed_tasks[0] == "gembench":
        tasks = GEMBENCH_TASKS
    else:
        tasks = parsed_tasks
    return tasks

def get_logdir(log_dir, exp_id):
    log_dir = os.path.join(log_dir, exp_id, datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))
    os.makedirs(log_dir, exist_ok=True)
    return log_dir

def update_config(cfg, updates):
    """Recursively update dictionary with another dictionary."""
    for key, value in updates.items():
        if isinstance(value, dict) and key in cfg:
            update_config(cfg[key], value)  # Recursively update sub-dictionaries
        else:
            cfg[key] = value

seed_everything(42)

class PolicyTrainer():
    def __init__(self, updates):
        with open("finegrained_policy/config.yaml", "r") as file:
            cfg = yaml.safe_load(file)
        update_config(cfg, updates)
        self.log_dir = get_logdir('runs', cfg['exp_id'])
        with open(f"{self.log_dir}/config.yaml", "w") as file:
            yaml.dump(cfg, file, default_flow_style=False)

        self.cfg = cfg
        self.verbose = cfg['verbose']

        NUM_TRAIN = cfg['train']['num_episodes']
        NUM_VAL = cfg['train']['val_num_episodes']
        BATCH_SIZE_TRAIN = cfg['train']['bs']
        BATCH_SIZE_VAL = cfg['train']['val_bs']
        if cfg['train']['lang_aug']:
            TRAIN_REPLAY_STORAGE_DIR = f"replay_gembench/replay_train_{NUM_TRAIN}_episodes"
            if cfg['with_val']:
                TEST_REPLAY_STORAGE_DIR = f"replay_gembench/replay_val_{NUM_VAL}_episodes"
                only_train = False
            else:
                TEST_REPLAY_STORAGE_DIR = None
                only_train = True
        else:
            TRAIN_REPLAY_STORAGE_DIR = f"replay_gembench/replay_train_{NUM_TRAIN}_episodes_wo_lang_aug"
            if cfg['with_val']:
                TEST_REPLAY_STORAGE_DIR = f"replay_gembench/replay_val_{NUM_VAL}_episodes_wo_lang_aug"
                only_train = False
            else:
                TEST_REPLAY_STORAGE_DIR = None
                only_train = True
        # TODO: allow multi-gpu training in the future
        devices = ['cuda:0']
        device = devices[0]

        TRAINING_ITERATIONS = int(cfg['train']['train_iter'] // (BATCH_SIZE_TRAIN * len(devices)))
        EVAL_ITERATIONS = int(cfg['train']['val_iter'] // (BATCH_SIZE_TRAIN * len(devices)))
        EPOCHS = cfg['train']['epochs']
        self.training_iterations = TRAINING_ITERATIONS
        self.eval_iterations = EVAL_ITERATIONS
        self.epochs = EPOCHS

        '''
        Create the model
        '''
        network = MVT(**cfg['mvt'], debug=cfg['debug']).to(device)
        self.agent = Agent(network, EPOCHS, TRAINING_ITERATIONS, cfg['train']['bs'], cfg['train']['lr'],
                           cfg['train']['gradient_accumulation'], cfg['debug'])

        '''
        Create the replay buffer
        '''
        tasks = get_tasks(cfg['tasks'])
        self.tasks = tasks
        get_dataset_func = lambda: get_dataset(
            tasks,
            BATCH_SIZE_TRAIN,
            BATCH_SIZE_VAL,
            TRAIN_REPLAY_STORAGE_DIR,
            TEST_REPLAY_STORAGE_DIR,
            config.DATA_DIR,
            NUM_TRAIN,
            NUM_VAL,
            cfg['train']['refresh_replay'],
            device,
            num_workers=cfg['train']['num_workers'],
            only_train=only_train,
            sample_distribution_mode=cfg['train']['sample_distribution_mode'],
            lang_level=cfg['lang_level'],
            lang_aug=cfg['train']['lang_aug']
        )
        self.train_dataset, self.val_dataset = get_dataset_func()

        self.prioritized_update = cfg['prioritized_update']
        if self.prioritized_update:
            self.prioritized_weight = torch.ones(len(tasks)).to(self.agent._device)
        else:
            self.prioritized_weight = None

    def train(self):
        start_epoch = 0
        end_epoch = self.epochs
        if self.cfg['resume'] != "":
            agent_path = self.cfg['resume']
            print(f"Recovering model and checkpoint from {self.cfg['resume']}")
            epoch = self.load_agent(agent_path, only_epoch=False)
            start_epoch = epoch + 1

        print("Start training ...", flush=True)
        i = start_epoch
        while True:
            if i == end_epoch:
                break

            print(f"Epoch [{i}]: Training on train dataset")
            self.agent.train()

            data_iter = iter(self.train_dataset)
            iter_command = range(self.training_iterations)

            for iteration in tqdm.tqdm(iter_command, position=0, leave=True):
                raw_batch = next(data_iter)
                batch = {
                    k: v.to(self.agent._device)
                    for k, v in raw_batch.items()
                    if type(v) == torch.Tensor
                }
                batch["tasks"] = raw_batch["tasks"]
                batch["lang_goal"] = raw_batch["lang_goal"]
                batch["step_lang_goal"] = raw_batch["step_lang_goal"]
                update_args = {
                    "step": iteration,
                }
                update_args.update(
                    {
                        "replay_sample": batch,
                        "reset_log": (iteration == 0),
                        "eval_log": self.verbose,
                        'prioritized_weight': self.prioritized_weight,
                        'all_tasks': self.tasks
                    }
                )
                self.agent.update(**update_args)

            if hasattr(self.agent, 'loss_log'):
                log = print_loss_log(self.agent)
            if self.verbose:
                eval_log = print_eval_log(self.agent)

            if self.cfg['with_val']:
                print(f"Epoch [{i}]: Eval on validation dataset")

                data_iter = iter(self.val_dataset)
                iter_command = range(self.eval_iterations)

                for iteration in tqdm.tqdm(iter_command, position=0, leave=True):
                    raw_batch = next(data_iter)
                    batch = {
                        k: v.to(self.agent._device)
                        for k, v in raw_batch.items()
                        if type(v) == torch.Tensor
                    }
                    batch["tasks"] = raw_batch["tasks"]
                    batch["lang_goal"] = raw_batch["lang_goal"]
                    batch["step_lang_goal"] = raw_batch["step_lang_goal"]
                    update_args = {
                        "step": iteration,
                        'val': True
                    }
                    update_args.update(
                        {
                            "replay_sample": batch,
                            "reset_log": (iteration == 0),
                            "eval_log": self.verbose,
                            'prioritized_update': self.prioritized_update,
                            'all_tasks': self.tasks
                        }
                    )
                    self.agent.update(**update_args)

                log = print_loss_log(self.agent)
                if self.verbose:
                    eval_log = print_eval_log(self.agent)
                with torch.no_grad():
                    if self.prioritized_update:
                        # calculate prioritized weight
                        mean_eval_trans = {key: sum(val) / len(val) for key, val in self.agent.eval_trans.items()}
                        mean_eval_rot_x = {key: sum(val) / len(val) / 360 for key, val in self.agent.eval_rot_x.items()}
                        mean_eval_rot_y = {key: sum(val) / len(val) / 360 for key, val in self.agent.eval_rot_y.items()}
                        mean_eval_rot_z = {key: sum(val) / len(val) / 360 for key, val in self.agent.eval_rot_z.items()}
                        mean_eval_grip = {key: sum(val) / len(val) for key, val in self.agent.eval_grip.items()}
                        mean_eval_coll = {key: sum(val) / len(val) for key, val in self.agent.eval_coll.items()}
                        mean_eval = torch.zeros(len(self.agent.eval_trans.keys())).to(self.agent._device)
                        for idx, key in enumerate(self.tasks):
                            mean_eval[idx] = (mean_eval_trans[key] + mean_eval_rot_x[key] + mean_eval_rot_y[key] +
                                            mean_eval_rot_z[key] + mean_eval_grip[key] + mean_eval_coll[key])
                        mean_eval = torch.exp(0.5*mean_eval)
                        self.prioritized_weight = torch.clip(self.prioritized_weight*mean_eval/torch.mean(mean_eval),
                                                             0.5, 2)
                        self.prioritized_weight /= self.prioritized_weight.mean()
                        # print(mean_eval)
                        # print(self.prioritized_weight)

            i += 1
            if (i+1) % self.cfg['train']['save_every'] == 0:
                self.save_agent(f"{self.log_dir}/model_{i}.pth", i)
                self.save_agent(f"{self.log_dir}/model_last.pth", i)

        print("[Finish]")

    def save_agent(self, path, epoch):
        model = self.agent._network
        optimizer = self.agent._optimizer
        lr_sched = self.agent._lr_sched

        if isinstance(model, DDP):
            model_state = model.module.state_dict()
        else:
            model_state = model.state_dict()

        torch.save(
            {
                "epoch": epoch,
                "model_state": model_state,
                "optimizer_state": optimizer.state_dict(),
                "lr_sched_state": lr_sched.state_dict(),
            },
            path,
        )

    def load_agent(self, agent_path, only_epoch=False):
        agent_path = agent_path+'/model_last.pth'
        checkpoint = torch.load(agent_path, map_location="cpu")
        epoch = checkpoint["epoch"]

        if not only_epoch:
            if hasattr(self.agent, "_q"):
                model = self.agent._q
            elif hasattr(self.agent, "_network"):
                model = self.agent._network
            optimizer = self.agent._optimizer
            lr_sched = self.agent._lr_sched

            if isinstance(model, DDP):
                model = model.module
            try:
                model.load_state_dict(checkpoint["model_state"])
            except RuntimeError:
                print(
                    "Failed to load the model"
                )

            if "optimizer_state" in checkpoint:
                optimizer.load_state_dict(checkpoint["optimizer_state"])
            else:
                print(
                    "WARNING: No optimizer_state in checkpoint" "KNOW WHAT YOU ARE DOING!!"
                )

            if "lr_sched_state" in checkpoint:
                lr_sched.load_state_dict(checkpoint["lr_sched_state"])
            else:
                print(
                    "WARNING: No lr_sched_state in checkpoint" "KNOW WHAT YOU ARE DOING!!"
                )

        return epoch

if __name__ == '__main__':
    torch.multiprocessing.set_start_method('spawn')

    # Create argument parser
    parser = argparse.ArgumentParser(description="args for policy trainer")

    # Define arguments
    parser.add_argument("--tag", type=str, default='test')
    parser.add_argument('--tasks', type=str, default='rlbench')
    parser.add_argument("--verbose", action="store_true", default=False)
    parser.add_argument("--resume", type=str, default='')
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=0.0000125)
    parser.add_argument("--gradient_accumulation", type=int, default=12)
    parser.add_argument("--debug", action="store_true", default=False)
    parser.add_argument("--lang_aug", action="store_true", default=False)
    parser.add_argument("--with_val", action="store_true", default=False)
    parser.add_argument("--prioritized_update", action="store_true", default=False)

    parser.add_argument("--rot_ver", type=int, default=0)
    parser.add_argument("--pre_image_process", type=int, default=3)


    # Parse arguments
    args = parser.parse_args()

    updates = {
        'exp_id': args.tag,
        'tasks': args.tasks,
        'verbose': args.verbose,
        'resume': args.resume,
        'debug': args.debug,
        'with_val': args.with_val,
        'prioritized_update': args.prioritized_update,
        'train': {'lr':args.lr, 'epochs': args.epochs, 'lang_aug': args.lang_aug,
                  'gradient_accumulation': args.gradient_accumulation},
        'mvt': {'rot_ver':args.rot_ver, 'pre_image_process': args.pre_image_process}
    }

    trainer = PolicyTrainer(updates)
    trainer.train()
