import re
from typing import Dict, List, Optional

from swift.plugin import ORM, orms
from swift.utils import get_logger

logger = get_logger()
"""
TO CUSTOMIZE REWARD FUNCTION:
    Step 1: Define a Reward Class
        Implement your custom reward calculation logic within the __call__ method.
        The method accepts the model's output completions and dataset columns (passed as kwargs) as input parameters.

    Step 2: Add your reward function to the orms registry:
        orms['my_reward_function'] = MyRewardFunction

    Step 3: Configure the Arguments
        Run the script with:
        --plugin /path/to/plugin.py \
        --reward_funcs my_reward_function
"""

class MultiModalAccuracyORM(ORM):

    def __call__(self, completions, solution, **kwargs) -> List[float]:
        """
        Reward function that checks if the completion is correct.
        Args:
            completions (list[str]): Generated outputs
            solution (list[str]): Ground Truths.

        Returns:
            list[float]: Reward scores
        """
        rewards = []
        for content, sol in zip(completions, solution):
            gt_answer = re.search(r'<answer>(.*?)</answer>', sol).group(1)
            gt_keypoints = re.search(r"keypoints for next step are (\[.+\])", gt_answer).group(1)
            gt_numbers = list(map(int, re.findall(r'\d+', gt_keypoints)))
            reward = 0.0
            violate = False
            try:
                answer = re.search(r'<answer>(.*?)</answer>', content).group(1)
                keypoints = re.search(r"keypoints for next step are (\[.+\])", answer).group(1)
                numbers = list(map(int, re.findall(r'\d+', keypoints)))
                for gt_num, num in zip(gt_numbers, numbers):
                    if abs(gt_num-num) > 3:
                        violate = True
                        break
                if not violate:
                    reward = 1.0
            except Exception:
                pass

            rewards.append(reward)
        return rewards

class MultiModalDenseAccuracyORM(ORM):

    def __call__(self, completions, solution, **kwargs) -> List[float]:
        """
        Reward function that checks if the completion is correct.
        Args:
            completions (list[str]): Generated outputs
            solution (list[str]): Ground Truths.

        Returns:
            list[float]: Reward scores
        """
        rewards = []
        for content, sol in zip(completions, solution):
            gt_answer = re.search(r'<answer>(.*?)</answer>', sol).group(1)
            gt_keypoints = re.search(r"keypoints for next step are (\[.+\])", gt_answer).group(1)
            gt_numbers = list(map(int, re.findall(r'\d+', gt_keypoints)))
            reward = 0.0
            error = 0.0
            try:
                answer = re.search(r'<answer>(.*?)</answer>', content).group(1)
                keypoints = re.search(r"keypoints for next step are (\[.+\])", answer).group(1)
                numbers = list(map(int, re.findall(r'\d+', keypoints)))
                for gt_num, num in zip(gt_numbers, numbers):
                    error += abs(gt_num-num)/(100*len(numbers))
                reward = 1.0-error
            except Exception:
                pass

            rewards.append(reward)
        return rewards

orms['external_keypoint_acc'] = MultiModalAccuracyORM
orms['external_keypoint_dense_acc'] = MultiModalDenseAccuracyORM