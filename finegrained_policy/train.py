# Train a policy to predict the fine-grained pos for the end-effector with local multi-view images
import yaml
import argparse
import os
import pprint
import socket
from collections import defaultdict
from datetime import datetime
import sys
sys.path.append('.')
sys.path.append('libs')
import torch
import torch.distributed as dist
import numpy as np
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

def is_port_available(port: int, host: str = "0.0.0.0") -> bool:
    """Check if a port is available for use."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.bind((host, port))  # Try to bind to the port
            return True  # Port is available
    except (socket.error, OSError):
        return False  # Port is already in use

def setup(rank, world_size):
    print(f"Rank {rank}: MASTER_ADDR={os.environ.get('MASTER_ADDR')}, MASTER_PORT={os.environ.get('MASTER_PORT')}")
    dist.init_process_group("nccl", rank=rank, world_size=world_size)  # Use "nccl" for CUDA

def gather_aggregated_logs(agent, rank, world_size, verbose=False):
    # Each rank computes its local metrics
    if hasattr(agent, 'loss_log'):
        local_log = print_loss_log(agent)
    else:
        return
    if verbose:
        rank_eval_log = print_eval_log(agent)

    # Convert metrics to tensors and prepare for gathering
    metrics = list(local_log.keys())
    local_tensors = {k: torch.tensor(v, dtype=torch.float16) for k, v in local_log.items()}

    # First stage: Calculate local means on each rank
    local_means = {k: t.mean().item() for k, t in local_tensors.items()}

    # Second stage: Gather means to rank 0
    gathered_means = defaultdict(list)
    if rank == 0:
        # Prepare storage for gathered means
        for k in metrics:
            gathered_means[k] = [torch.zeros(1).to(f'cuda:{rank}') for _ in range(world_size)]

    # Gather each metric separately
    for k in metrics:
        local_mean_tensor = torch.tensor(local_means[k], device=f'cuda:{rank}').unsqueeze(0)
        dist.gather(local_mean_tensor,
                    gathered_means[k] if rank == 0 else None,
                    dst=0)

    # Process and print on rank 0
    if rank == 0:
        # Convert gathered means to numpy
        global_stats = {}
        for k in metrics:
            means = torch.stack(gathered_means[k]).cpu().numpy().flatten()
            global_stats[k] = {
                'mean': np.mean(means),
                'std': np.std(means),
                'min': np.min(means),
                'max': np.max(means),
                'per_rank': means.tolist()  # Keep individual rank values
            }

        # Print formatted output
        print("\n=== Metrics Across Ranks ===")
        print("{:<15} {:<10} {:<10} {:<10} {:<10}".format(
            "Metric", "Mean", "Std", "Min", "Max"))

        for metric in sorted(metrics):
            stats = global_stats[metric]
            print("{:<15} {:<10.6f} {:<10.6f} {:<10.6f} {:<10.6f}".format(
                metric, stats['mean'], stats['std'], stats['min'], stats['max']))

    # Sync all ranks
    dist.barrier()

def experiment(rank, cfg, world_size, log_dir):
    seed_everything(42+rank)
    setup(rank, world_size)

    verbose = cfg['verbose']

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
    TRAINING_ITERATIONS = int(cfg['train']['train_iter'] // (BATCH_SIZE_TRAIN * world_size))
    EVAL_ITERATIONS = int(cfg['train']['val_iter'] // (BATCH_SIZE_TRAIN * world_size))
    EPOCHS = cfg['train']['epochs']

    if rank == 0:
        print('Note: the actual batch size is batch_size*num_gpu*gradient_accumulation:'
              '{}'.format(BATCH_SIZE_TRAIN*world_size*(cfg['train']['gradient_accumulation'])))

    '''
    Create the model
    '''
    torch.cuda.set_device(rank)
    torch.cuda.empty_cache()
    network = MVT(**cfg['mvt'], debug=cfg['debug'], rank=rank).to(f"cuda:{rank}")
    network = DDP(network, device_ids=[rank])
    agent = Agent(rank, network, EPOCHS, TRAINING_ITERATIONS, cfg['train']['bs'], cfg['train']['lr']*world_size,
                       cfg['train']['gradient_accumulation'], cfg['debug'])
    '''
    Create the replay buffer
    '''
    tasks = get_tasks(cfg['tasks'])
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
        rank,
        num_workers=cfg['train']['num_workers'],
        only_train=only_train,
        sample_distribution_mode=cfg['train']['sample_distribution_mode'],
        lang_level=cfg['lang_level'],
        lang_aug=cfg['train']['lang_aug']
    )
    train_dataset, val_dataset = get_dataset_func()

    start_epoch = 0
    end_epoch = EPOCHS
    if cfg['resume'] != "":
        agent_path = cfg['resume']
        print(f"Recovering model and checkpoint from {cfg['resume']}")
        agent, epoch = load_agent(agent, agent_path, only_epoch=False)
        start_epoch = epoch + 1

    print("Start training ...", flush=True)
    i = start_epoch
    while True:
        if i == end_epoch:
            break

        if rank == 0:
            print(f"Epoch [{i}]: Training on train dataset")
        agent.train()

        data_iter = iter(train_dataset)
        iter_command = range(TRAINING_ITERATIONS)

        for iteration in tqdm.tqdm(iter_command, disable=(rank != 0), position=0, leave=True):
            raw_batch = next(data_iter)
            batch = {
                k: v.to(agent._device)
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
                    "eval_log": verbose,
                    'all_tasks': tasks
                }
            )
            # print(batch['step_lang_goal'])
            agent.update(**update_args)

        gather_aggregated_logs(agent, rank, world_size, verbose)

        if cfg['with_val']:
            if rank == 0:
                print(f"Epoch [{i}]: Eval on validation dataset")

            data_iter = iter(val_dataset)
            iter_command = range(EVAL_ITERATIONS)

            for iteration in tqdm.tqdm(iter_command, disable=(rank != 0), position=0, leave=True):
                raw_batch = next(data_iter)
                batch = {
                    k: v.to(agent._device)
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
                        "eval_log": verbose,
                        'all_tasks': tasks
                    }
                )
                # print(batch['step_lang_goal'])
                agent.update(**update_args)

            gather_aggregated_logs(agent, rank, world_size, verbose)

        i += 1
        if rank == 0:
            if (i+1) % cfg['train']['save_every'] == 0:
                save_agent(f"{log_dir}/model_{i}.pth", i, agent)
                save_agent(f"{log_dir}/model_last.pth", i, agent)

    print("[Finish]")
    dist.destroy_process_group()

def save_agent(path, epoch, agent):
    model = agent._network
    optimizer = agent._optimizer
    lr_sched = agent._lr_sched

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

def load_agent(agent, agent_path, only_epoch=False):
    agent_path = agent_path+'/model_last.pth'
    checkpoint = torch.load(agent_path, map_location="cpu")
    epoch = checkpoint["epoch"]

    if not only_epoch:
        if hasattr(agent, "_q"):
            model = agent._q
        elif hasattr(agent, "_network"):
            model = agent._network
        optimizer = agent._optimizer
        lr_sched = agent._lr_sched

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

    return agent, epoch

if __name__ == '__main__':
    # Create argument parser
    parser = argparse.ArgumentParser(description="args for policy trainer")

    # Define arguments
    parser.add_argument("--tag", type=str, default='test')
    parser.add_argument('--tasks', type=str, default='rlbench')
    parser.add_argument("--verbose", action="store_true", default=False)
    parser.add_argument("--resume", type=str, default='')
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--num_episodes", type=int, default=100)
    parser.add_argument("--lr", type=float, default=0.0000125)
    parser.add_argument("--gradient_accumulation", type=int, default=16)
    parser.add_argument("--debug", action="store_true", default=False)
    parser.add_argument("--lang_level", type=int, default=1)
    parser.add_argument("--lang_aug", action="store_true", default=False)
    parser.add_argument("--with_val", action="store_true", default=False)
    parser.add_argument("--prioritized_update", action="store_true", default=False)

    parser.add_argument("--rot_ver", type=int, default=0)
    parser.add_argument("--pre_image_process", type=int, default=2)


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
        'lang_level': args.lang_level,
        'train': {'lr':args.lr, 'epochs': args.epochs, 'lang_aug': args.lang_aug, 'num_episodes': args.num_episodes,
                  'gradient_accumulation': args.gradient_accumulation},
        'mvt': {'rot_ver':args.rot_ver, 'pre_image_process': args.pre_image_process, 'step_lang_type': args.lang_level}
    }

    with open("finegrained_policy/config.yaml", "r") as file:
        cfg = yaml.safe_load(file)
    update_config(cfg, updates)
    log_dir = get_logdir('runs', cfg['exp_id'])
    with open(f"{log_dir}/config.yaml", "w") as file:
        yaml.dump(cfg, file, default_flow_style=False)

    world_size = torch.cuda.device_count()  # Number of GPUs
    print(f'there are {world_size} available gpu')

    port = 29500
    host = "127.0.0.1"
    while not is_port_available(port, host):
        port += 1
    os.environ['MASTER_ADDR'] = host
    os.environ['MASTER_PORT'] = str(port)

    # for rtx 4090, we do not have nvlink
    os.environ["NCCL_P2P_DISABLE"] = "1"

    torch.multiprocessing.spawn(experiment, args=(cfg, world_size, log_dir), nprocs=world_size)

