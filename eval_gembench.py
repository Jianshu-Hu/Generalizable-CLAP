import argparse
import yaml
import torch
import os
import csv
from multiprocessing import Value
from copy import deepcopy
import numpy as np
import cv2
import shutil

from natsort import natsorted
from datetime import datetime

from finegrained_policy.model import MVT
from finegrained_policy.agent import Agent

from libs.peract.helpers.utils import create_obs_config
from rlbench.action_modes.gripper_action_modes import Discrete
from rlbench.action_modes.action_mode import MoveArmThenGripper
from rlbench.backend import task as rlbench_task
from rlbench.backend.utils import task_file_to_task_class
from yarr.utils.rollout_generator import RolloutGenerator
from yarr.utils.stat_accumulator import SimpleAccumulator
from yarr.agents.agent import VideoSummary

from utils.peract_utils import (
    CAMERAS,
    IMAGE_SIZE,
)
from utils.rlbench_planning import (
    EndEffectorPoseViaPlanning2 as EndEffectorPoseViaPlanning,
)
from utils.rvt2_rlbench_env import (
    CustomMultiTaskRLBenchEnv2 as CustomMultiTaskRLBenchEnv,
)
from utils.rvt_utils import (
    GEMBENCH_TASKS, GEMBENCH_TASKS_L2, GEMBENCH_TASKS_L3, GEMBENCH_TASKS_L4
)

from swift.utils import seed_everything
seed_everything(42)

class WholeEvaluator():
    def __init__(self, args):
        # generation_config
        self.device = 'cuda:0'

        if args.results_folder == '':
            args.results_folder = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        policy_model_ckpt_dir, _ = args.policy_model_ckpt.split('/')
        self.log_dir = f"saved_ckpts/{policy_model_ckpt_dir}/eval/{args.results_folder}"
        os.makedirs(self.log_dir, exist_ok=True)
        with open(f"{self.log_dir}/eval_arg.yaml", "w") as file:
            yaml.dump(args, file, default_flow_style=False)

        self.args = args
        self.tasks = args.tasks

        '''
        load fine-grained policy 
        '''
        with open(f"saved_ckpts/{policy_model_ckpt_dir}/config.yaml", "r") as file:
            cfg = yaml.safe_load(file)
        network = MVT(**cfg['mvt'], debug=cfg['debug'], rank=0).to(self.device)
        TRAINING_ITERATIONS = int(cfg['train']['train_iter'] // (cfg['train']['bs']))
        EPOCHS = cfg['train']['epochs']

        self.agent = Agent(0, network, EPOCHS, TRAINING_ITERATIONS, cfg['train']['bs'], cfg['train']['lr'],
                           cfg['train']['gradient_accumulation'], cfg['debug'])
        agent_path = 'saved_ckpts/'+args.policy_model_ckpt
        print(f"Recovering model and checkpoint from {agent_path}")
        checkpoint = torch.load(agent_path, map_location="cpu", weights_only=True)
        self.agent._network.load_state_dict(checkpoint["model_state"])
        self.agent.eval()
        self.agent.prepare_models(args.lang_model_ckpt, args.keypoint_model_ckpt)

        if args.debug:
            print('---------------------debug mode---------------------')
            print(f'Some additional files will be saved in {os.getcwd()}')
            self.agent.debug = True
            self.agent._network.debug = True
        else:
            self.agent.debug = False
            self.agent._network.debug = False


        camera_resolution = [IMAGE_SIZE, IMAGE_SIZE]
        self.obs_config = create_obs_config(CAMERAS, camera_resolution, method_name="")

        gripper_mode = Discrete()
        arm_action_mode = EndEffectorPoseViaPlanning()
        self.action_mode = MoveArmThenGripper(arm_action_mode, gripper_mode)


    @torch.no_grad()
    def eval(self):
        # RLBench tasks
        task_files = [
            t.replace(".py", "")
            for t in os.listdir(rlbench_task.TASKS_PATH)
            if t != "__init__.py" and t.endswith(".py")
        ]

        task_classes = []
        task_var = []
        if self.tasks[0] == "l1":
            self.tasks = GEMBENCH_TASKS
        elif self.tasks[0] == "l2":
            self.tasks = GEMBENCH_TASKS_L2
        elif self.tasks[0] == "l3":
            self.tasks = GEMBENCH_TASKS_L3
        elif self.tasks[0] == "l4":
            self.tasks = GEMBENCH_TASKS_L4
        print(f"evaluate on {len(self.tasks)} tasks: ", self.tasks)

        for task in self.tasks:
            _task, _var = task.split('+')
            if _task not in task_files:
                raise ValueError("Task %s not recognised!." % _task)
            task_classes.append(task_file_to_task_class(_task))
            task_var.append(int(_var))

        if len(self.tasks) == 1  and self.tasks[0] == 'put_all_groceries_in_cupboard+0':
            episode_length = 40
            print('Note: there are 35 steps to finish this task, so we increase the episode length.'
                  'It is better to evaluate put_all_groceries_in_cupboard+0 separately to avoid long evaluation time')
        else:
            episode_length = 25
        headless = True
        start_episode = 0
        eval_episodes = 20
        save_video = True
        replay_ground_truth = False
        eval_env = CustomMultiTaskRLBenchEnv(
            task_classes=task_classes,
            observation_config=self.obs_config,
            action_mode=self.action_mode,
            dataset_root=self.args.eval_datafolder,
            episode_length=episode_length,
            headless=headless,
            swap_task_every=eval_episodes,
            include_lang_goal_in_obs=True,
            time_in_state=True,
            record_every_n=1 if save_video else -1,
        )

        eval_env.eval = True

        # create metric saving writer
        csv_file = "eval_results.csv"
        if not os.path.exists(os.path.join(self.log_dir, csv_file)):
            with open(os.path.join(self.log_dir, csv_file), "w") as csv_fp:
                fieldnames = ["task", "success rate", "length", "total_transitions"]
                csv_writer = csv.DictWriter(csv_fp, fieldnames=fieldnames)
                csv_writer.writeheader()

        # evaluate agent
        rollout_generator = RolloutGenerator(self.device)
        stats_accumulator = SimpleAccumulator(eval_video_fps=30)

        step_signal = Value("i", -1)

        eval_env.launch()

        scores = []
        num_tasks = len(self.tasks)
        for task_id in range(num_tasks):
            task_name = self.tasks[task_id]
            self.agent.task_name = self.tasks[task_id].split('+')[0]

            variation_id = task_var[task_id]
            task_rewards = []
            for ep in range(start_episode, start_episode + eval_episodes):
                episode_rollout = []
                generator = rollout_generator.generator(
                    step_signal=step_signal,
                    env=eval_env,
                    agent=self.agent,
                    episode_length=episode_length,
                    timesteps=1,
                    eval=True,
                    eval_demo_seed=ep,
                    variation_id=variation_id,
                    record_enabled=False,
                    replay_ground_truth=replay_ground_truth,
                )
                try:
                    for replay_transition in generator:
                        episode_rollout.append(replay_transition)
                except StopIteration as e:
                    continue
                except Exception as e:
                    if len(episode_rollout) > 0:
                        episode_rollout[-1].terminal = True
                    else:
                        continue

                for transition in episode_rollout:
                    stats_accumulator.step(transition, True)
                    current_task_id = transition.info["active_task_id"]
                    # assert current_task_id == task_id

                reward = episode_rollout[-1].reward
                task_rewards.append(reward)
                lang_goal = eval_env._lang_goal
                print(
                    f"Evaluating {task_name} | Episode {ep} | Score: {reward} | Episode Length: {len(episode_rollout)} | Lang Goal: {lang_goal}"
                )

            # report summaries
            summaries = []
            summaries.extend(stats_accumulator.pop())

            # writer csv first
            with open(os.path.join(self.log_dir, csv_file), "a") as csv_fp:
                fieldnames = ["task", "success rate", "length", "total_transitions"]
                csv_writer = csv.DictWriter(csv_fp, fieldnames=fieldnames)
                csv_results = {"task": task_name}
                for s in summaries:
                    if s.name == "eval_envs/return":
                        csv_results["success rate"] = s.value
                    elif s.name == "eval_envs/length":
                        csv_results["length"] = s.value
                    elif s.name == "eval_envs/total_transitions":
                        csv_results["total_transitions"] = s.value
                    if "eval" in s.name:
                        s.name = "%s/%s" % (s.name, task_name)
                csv_writer.writerow(csv_results)

            if len(summaries) > 0:
                task_score = [
                    s.value for s in summaries if f"eval_envs/return/{task_name}" in s.name
                ][0]
            else:
                task_score = "unknown"

            print(f"[Evaluation] Finished {task_name} | Final Score: {task_score}\n")

            scores.append(task_score)

            if save_video:
                video_image_folder = self.log_dir + f"/tmp/{task_name}"
                num_succ_video = 10
                num_fail_video = 10
                record_fps = 25
                record_folder = os.path.join(self.log_dir, "videos")
                os.makedirs(record_folder, exist_ok=True)
                video_success_cnt = 0
                video_fail_cnt = 0
                video_cnt = 0
                for summary in summaries:
                    if isinstance(summary, VideoSummary):
                        video = deepcopy(summary.value)
                        video = np.transpose(video, (0, 2, 3, 1))
                        video = video[:, :, :, ::-1]
                        if (task_rewards[video_cnt] > 99 and video_success_cnt < num_succ_video) or \
                                (not task_rewards[video_cnt] > 99 and video_fail_cnt < num_fail_video):
                            if task_rewards[video_cnt] > 99:
                                video_path = os.path.join(
                                    record_folder,
                                    f"{task_name}_success_{video_success_cnt}.mp4",
                                )
                                video_success_cnt += 1
                            else:
                                video_path = os.path.join(
                                    record_folder, f"{task_name}_fail_{video_fail_cnt}.mp4"
                                )
                                video_fail_cnt += 1
                            video_cnt += 1
                            os.makedirs(video_image_folder, exist_ok=True)
                            for idx in range(len(video) - 10):
                                cv2.imwrite(
                                    os.path.join(video_image_folder, f"{idx}.png"), video[idx]
                                )
                            images_path = os.path.join(video_image_folder, r"%d.png")
                            palette_path = os.path.join(video_image_folder, 'palette.png')
                            os.system(
                                "ffmpeg -i {} -vf palettegen {} -hide_banner -loglevel error".format(
                                    images_path, palette_path
                                )
                            )
                            os.system(
                                "ffmpeg -framerate {} -i {} -i {} -lavfi paletteuse {} -hide_banner -loglevel error".format(
                                    record_fps, images_path, palette_path, video_path
                                )
                            )
                            print(f'video saved - {task_name}')
                            shutil.rmtree(video_image_folder)

        eval_env.shutdown()
        csv_fp.close()
        return scores


if __name__ == "__main__":
    # Create argument parser
    parser = argparse.ArgumentParser(description="args for evaluating finetuned VLM")

    # Define arguments
    parser.add_argument("--results_folder", type=str, default='')
    parser.add_argument("--eval_datafolder", type=str, default='data/gembench/test/')
    parser.add_argument("--tasks", nargs='+', default=['stack_cups',
                                                 'insert_onto_square_peg', 'open_drawer'])
    parser.add_argument("--lang_model_ckpt", type=str, default=None)
    parser.add_argument("--keypoint_model_ckpt", type=str, required=True)
    parser.add_argument("--policy_model_ckpt", type=str, required=True)
    parser.add_argument("--debug", action='store_true')

    # Parse arguments
    args = parser.parse_args()

    evaluator = WholeEvaluator(args)
    evaluator.eval()