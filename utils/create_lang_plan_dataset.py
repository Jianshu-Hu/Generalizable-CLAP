import json
import os
import sys

sys.path.append('utils')
sys.path.append('./')
from rvt_utils import (RLBENCH_TASKS, COLOSSEUM_RLBENCH_TASKS,
                             GEMBENCH_TASKS, GEMBENCH_TASKS_L2, GEMBENCH_TASKS_L3, GEMBENCH_TASKS_L4)
from vlm_utils import low_level_instruction, lang_plan_data
from peract_utils import (
    CAMERAS,
    IMAGE_SIZE,
)
from rlbench_planning import (
    EndEffectorPoseViaPlanning2 as EndEffectorPoseViaPlanning,
)
from rvt2_rlbench_env import (
    CustomMultiTaskRLBenchEnv2 as CustomMultiTaskRLBenchEnv,
)
from libs.peract.helpers.utils import create_obs_config

from rlbench.backend.utils import task_file_to_task_class
from rlbench.backend import task as rlbench_task
from rlbench.action_modes.gripper_action_modes import Discrete
from rlbench.action_modes.action_mode import MoveArmThenGripper


def create_dataset(tasks, data_filename):
    task_files = [
        t.replace(".py", "")
        for t in os.listdir(rlbench_task.TASKS_PATH)
        if t != "__init__.py" and t.endswith(".py")
    ]

    task_classes = []
    for task in tasks:
        if task not in task_files:
            raise ValueError("Task %s not recognised!." % task)
        task_classes.append(task_file_to_task_class(task))

    camera_resolution = [IMAGE_SIZE, IMAGE_SIZE]
    obs_config = create_obs_config(CAMERAS, camera_resolution, method_name="")

    gripper_mode = Discrete()
    arm_action_mode = EndEffectorPoseViaPlanning()
    action_mode = MoveArmThenGripper(arm_action_mode, gripper_mode)

    env = CustomMultiTaskRLBenchEnv(
        task_classes=task_classes,
        observation_config=obs_config,
        action_mode=action_mode,
        episode_length=25,
        headless=True,
        # include_lang_goal_in_obs=True,
        # time_in_state=True,
        # record_every_n=1 if save_video else -1,
    )
    env.launch()

    data = []
    for i, task_class in enumerate(task_classes):
        task_name = tasks[i]

        _task = env._rlbench_env.get_task(task_class)
        variation_count = _task.variation_count()
        _task._scene.task.init_task()
        for variation in range(variation_count):
            print(f'creating lang plan for {task_name} variation {variation}')
            if data_filename.startswith('val_'):
                aug_num = 1
            else:
                aug_num = 5
            for _aug_num in range(aug_num):
                lang_goal = _task._scene.task.init_episode(variation)[0]
                # print(f'lang goal: {lang_goal}')
                if task_name == 'slide_block_to_color_target':
                    # there are two ways to solve the task with different number of steps
                    step_lang_instructions = low_level_instruction(lang_goal, task_name,
                                                                   lang_level=1, lang_aug=False,
                                                                   num_episodes_keypoints=2)
                    for step_idx in range(len(step_lang_instructions)):
                        new_sample = lang_plan_data(task_name, lang_goal, step_lang_instructions, step_idx)
                        if _aug_num == 0:
                            print(new_sample)
                        data.append(new_sample)

                    step_lang_instructions = low_level_instruction(lang_goal, task_name,
                                                                   lang_level=1, lang_aug=False,
                                                                   num_episodes_keypoints=5)
                    for step_idx in range(len(step_lang_instructions)):
                        new_sample = lang_plan_data(task_name, lang_goal, step_lang_instructions, step_idx)
                        if _aug_num == 0:
                            print(new_sample)
                        data.append(new_sample)
                elif task_name == 'sweep_to_dustpan_of_size':
                    # there are two ways to solve the task with different number of steps
                    step_lang_instructions = low_level_instruction(lang_goal, task_name,
                                                                   lang_level=1, lang_aug=False,
                                                                   num_episodes_keypoints=4)
                    for step_idx in range(len(step_lang_instructions)):
                        new_sample = lang_plan_data(task_name, lang_goal, step_lang_instructions, step_idx)
                        if _aug_num == 0:
                            print(new_sample)
                        data.append(new_sample)

                    step_lang_instructions = low_level_instruction(lang_goal, task_name,
                                                                   lang_level=1, lang_aug=False,
                                                                   num_episodes_keypoints=5)
                    for step_idx in range(len(step_lang_instructions)):
                        new_sample = lang_plan_data(task_name, lang_goal, step_lang_instructions, step_idx)
                        if _aug_num == 0:
                            print(new_sample)
                        data.append(new_sample)
                else:
                    step_lang_instructions = low_level_instruction(lang_goal, task_name, lang_level=1, lang_aug=False)
                    for step_idx in range(len(step_lang_instructions)):
                        new_sample = lang_plan_data(task_name, lang_goal, step_lang_instructions, step_idx)
                        if _aug_num == 0:
                            print(new_sample)
                        data.append(new_sample)
    # Write updated data back to the file
    with open('utils/language_plan/' + data_filename, "w") as f:
        for item in data:
            f.write(json.dumps(item) + "\n")

    env.shutdown()

if __name__ == '__main__':
    tasks_lists = []
    data_filenames = []

    tasks_lists.append([RLBENCH_TASKS])
    data_filenames.append(f'rlbench_lang_plan.jsonl')
    tasks_lists.append([RLBENCH_TASKS])
    data_filenames.append(f'val_rlbench_lang_plan.jsonl')

    tasks_lists.append([COLOSSEUM_RLBENCH_TASKS])
    data_filenames.append(f'colosseum_lang_plan.jsonl')
    tasks_lists.append([COLOSSEUM_RLBENCH_TASKS])
    data_filenames.append(f'val_colosseum_lang_plan.jsonl')

    tasks_lists.append([GEMBENCH_TASKS, GEMBENCH_TASKS_L2, GEMBENCH_TASKS_L3, GEMBENCH_TASKS_L4])
    data_filenames.append(f'gembench_lang_plan.jsonl')
    tasks_lists.append([GEMBENCH_TASKS, GEMBENCH_TASKS_L2, GEMBENCH_TASKS_L3, GEMBENCH_TASKS_L4])
    data_filenames.append(f'val_gembench_lang_plan.jsonl')

    for tasks_list, data_filename in zip(tasks_lists, data_filenames):
        unique_tasks = []
        for tasks in tasks_list:
            for task in tasks:
                if '+' in task:
                    _task, _var = task.split('+')
                else:
                    _task = task
                if _task not in unique_tasks:
                    unique_tasks.append(_task)
        create_dataset(unique_tasks, data_filename)