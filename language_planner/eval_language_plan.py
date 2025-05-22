import os
import base64
import pickle
import argparse
import sys

sys.path.append('.')
sys.path.append('libs')
from peract_colab.rlbench.utils import get_stored_demo
from utils.vlm_utils import sampling_data_idx
from utils.peract_utils import EPISODE_FOLDER, keypoint_discovery

os.environ['CUDA_VISIBLE_DEVICES'] = '0'

from swift.llm import (
    InferEngine, InferRequest, PtEngine, RequestConfig, get_template, load_dataset, load_image
)
from swift.utils import get_model_parameter_info, get_logger, seed_everything
logger = get_logger()
seed_everything(42)
import config
from eval import GeneralEvaluator

class Evaluator(GeneralEvaluator):
    def __init__(self, args):
        super().__init__(args)
        self.eval_keypoints_only = args.eval_keypoints_only

    def eval_with_single_prompt(self):
        episode_idx = 1
        variation_id = 0
        data_path = config.DATA_DIR + '/train/' + f'{self.args.task_name}/variation{variation_id}/episodes'
        print(f'eval with data in {data_path}')

        varation_descs_pkl_file = os.path.join(
            data_path, f'episode{episode_idx}', 'variation_descriptions.pkl'
        )
        with open(varation_descs_pkl_file, "rb") as f:
            descs = pickle.load(f)

        num_time_steps = len(os.listdir(os.path.join(data_path, EPISODE_FOLDER % episode_idx, 'front_rgb')))
        demo = get_stored_demo(data_path=data_path, index=episode_idx)
        # extract keypoints
        episode_keypoints = keypoint_discovery(demo, self.args.task_name)
        print(f'Load episode {episode_idx}:' + descs[0] + '.')
        print('Episode keypoints: ')
        print(episode_keypoints)
        if self.eval_keypoints_only:
            samples_to_eval = sampling_data_idx(2, num_time_steps, episode_keypoints)
        else:
            samples_to_eval = sampling_data_idx(1, num_time_steps, episode_keypoints)

        for img_idx in samples_to_eval:
            print(f'analyze img {img_idx}')
            with open(data_path+f'/episode{episode_idx}/front_rgb/{img_idx}.png', "rb") as img_file:
                img_bytes = base64.b64encode(img_file.read()).decode("utf-8")
            # single_data = {'messages':[{'role':'user',
            #                            'content':'<image>What is the next step for solving the task: '+descs[0]+'?'}],
            #                'images':[{'bytes': None,
            #                           'path':data_path+f'/front_rgb/{img_idx}.png'}]}
            single_data = {'messages':[{'role':'user',
                                       'content':'<image>What is the next step for solving the task: '+descs[0]+'?'}],
                           'images':[{'bytes': img_bytes,
                                      'path': None}]}

            self.infer_stream(self.engine, InferRequest(**single_data))
            print('-' * 50)



if __name__ == '__main__':
    # Create argument parser
    parser = argparse.ArgumentParser(description="args for evaluating finetuned VLM")

    # Define arguments
    parser.add_argument("--model_ckpt", type=str, required=True)
    parser.add_argument("--eval_keypoints_only", action='store_true', default=False)

    # Parse arguments
    args = parser.parse_args()

    eval_module = Evaluator(args)
    eval_module.eval_with_single_prompt()
