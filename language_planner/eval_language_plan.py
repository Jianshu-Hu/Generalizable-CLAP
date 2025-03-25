import os
from IPython.display import display
import base64
import pickle
import argparse
import sys

sys.path.append('.')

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

    def eval_with_single_prompt(self):
        episode_idx = 1
        data_path = config.DATA_DIR + '/train/' + f'{self.args.task_name}/all_variations/episodes'
        print(f'eval with data in {data_path}')
        varation_descs_pkl_file = os.path.join(
            data_path, f'episode{episode_idx}', 'variation_descriptions.pkl'
        )
        with open(varation_descs_pkl_file, "rb") as f:
            descs = pickle.load(f)
        for img_idx in range(0, len(os.listdir(data_path+f'/episode{episode_idx}/front_rgb')), 5):
            print(f'analyze img {img_idx}')
            with open(data_path+f'/episode{episode_idx}/front_rgb/{img_idx}.png', "rb") as img_file:
                img_bytes = base64.b64encode(img_file.read()).decode("utf-8")
            # single_data = {'messages':[{'role':'user',
            #                            'content':'<image>What is the current step for solving the task: '+descs[0]+'?'},
            #                           {'role':'assistant',
            #                            'content':'The arm stack the green cup onto the magenta cup.'}],
            #                'images':[{'bytes': None,
            #                           'path':data_path+f'/front_rgb/{img_idx}.png'}]}
            single_data = {'messages':[{'role':'user',
                                       'content':'<image>What is the current step for solving the task: '+descs[0]+'?'},
                                      {'role':'assistant',
                                       'content':'The arm stack the green cup onto the magenta cup.'}],
                           'images':[{'bytes': img_bytes,
                                      'path': None}]}

            self.infer_stream(self.engine, InferRequest(**single_data))
            print('-' * 50)



if __name__ == '__main__':
    # Create argument parser
    parser = argparse.ArgumentParser(description="args for evaluating finetuned VLM")

    # Define arguments
    parser.add_argument("--task_name", type=str, default='stack_cups')
    parser.add_argument("--model_ckpt", type=str, required=True)
    parser.add_argument("--data_name", type=str, default='language_plan')
    parser.add_argument("--lang_level", type=int, default=0)

    # Parse arguments
    args = parser.parse_args()

    eval_module = Evaluator(args)
    eval_module.eval_with_single_prompt()