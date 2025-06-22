import os
import pickle
import json
import argparse

import numpy as np
import torch

os.environ['CUDA_VISIBLE_DEVICES'] = '0'
import config
from utils.vlm_utils import dataset_name, extract_step_lang_keypoint

from swift.llm import (
    InferEngine, InferRequest, PtEngine, RequestConfig, get_template, load_dataset, load_image
)
from swift.utils import get_model_parameter_info, get_logger, seed_everything
logger = get_logger()
seed_everything(42)

class GeneralEvaluator():
    def __init__(self, args):
        # model
        last_model_checkpoint = args.model_ckpt
        with open(last_model_checkpoint+'/local_args.json', 'r') as f:
            json_args = json.load(f)
        # Convert existing args to a dictionary
        args_dict = vars(args)
        # Update args_dict with JSON values. Only add missing keys
        for key, value in json_args.items():
            if key not in args_dict:
                args_dict[key] = value

        # Convert back to Namespace (optional, if you need to keep it as Namespace)
        args = argparse.Namespace(**args_dict)
        self.args = args

        self.output_dir = last_model_checkpoint + '/eval_results'
        model_id_or_path = 'Qwen/Qwen2.5-VL-3B-Instruct'
        system = 'You are a helpful assistant.'
        infer_backend = 'pt'

        # generation_config
        self.max_new_tokens = 1024
        self.temperature = 0
        self.stream = True

        # Get model and template, and load LoRA weights.
        self.engine = PtEngine(model_id_or_path, adapters=[last_model_checkpoint])
        template = get_template(self.engine.model_meta.template, self.engine.tokenizer, default_system=system)
        # The default mode of the template is 'pt', so there is no need to make any changes.
        # template.set_mode('pt')

        model_parameter_info = get_model_parameter_info(self.engine.model)
        logger.info(f'model_parameter_info: {model_parameter_info}')

        # dataset
        self.dataset = []
        if not self.args.val:
            for _task in args.task_name:
                data_path = dataset_name(config.DATA_DIR, _task, args)
                if data_path.endswith('/'):
                    data_path += 'keypoints.jsonl'
                self.dataset.append(data_path)
        else:
            for _task in args.task_name:
                if args.data_type in ['lang_plan']:
                    val_data_path = config.DATA_DIR + (f'/val/{_task}/'
                                                       f'val_{args.data_type}_sampling_2_wo_lang_aug.jsonl')
                elif args.data_type in ['multi_view_lang_plan', 'keypoints']:
                    val_data_path = config.DATA_DIR + (f'/val/{_task}/'
                                                f'val_{args.data_type}_cot_{args.cot}_sampling_2_aug_3_wo_lang_aug/keypoints.jsonl')
                elif args.data_type in ['lang_keypoints']:
                    val_data_path = config.DATA_DIR + (f'/val/{_task}/'
                                f'val_{args.data_type}_cot_{args.cot}_sampling_2_aug_3_wo_lang_aug/keypoints.jsonl')

                if os.path.exists(val_data_path):
                    self.dataset.append(val_data_path)
                else:
                    print(f'expected validation data in {val_data_path} does not exist.')
        logger.info(f'eval with {self.dataset}')

    # Streaming inference and save images from the validation set.
    # The batch processing code can be found here: https://github.com/modelscope/ms-swift/blob/main/examples/infer/demo_mllm.py
    def infer_stream(self, engine: InferEngine, infer_request: InferRequest):
        request_config = RequestConfig(max_tokens=self.max_new_tokens, temperature=self.temperature, stream=self.stream)
        gen_list = engine.infer([infer_request], request_config)
        for mesg in infer_request.messages:
            if mesg['role'] == 'system':
                system_prompt = mesg['content']
                print(f'system prompt: {system_prompt}\n', end='')
            elif mesg['role'] == 'user':
                query = mesg['content']
                print(f'query: {query}\n', end='')
            elif mesg['role'] == 'assistant':
                gt = mesg['content']
                print(f'gt: {gt}\n', end='')
        print('response: ', end='')

        response = ''
        for resp in gen_list[0]:
            if resp is None:
                continue
            delta = resp.choices[0].delta.content
            response += delta
            print(delta, end='', flush=True)
        print()
        return gt, response

    def eval(self):
        # dataset
        data_seed = 42
        split_dataset_ratio = 0.01
        num_proc = 4
        strict = False
        # Due to the data_seed setting, the validation set here is the same as the validation set used during training.
        if not self.args.val:
            _, val_dataset = load_dataset(self.dataset, split_dataset_ratio=split_dataset_ratio, num_proc=num_proc,
                                          strict=strict, seed=data_seed)
        else:
            _, val_dataset = load_dataset(self.dataset, split_dataset_ratio=1.0,
                                                num_proc=num_proc, seed=data_seed)
        val_dataset = val_dataset.select(np.random.randint(0, len(val_dataset), 1000))  # Take 1000 items

        print(f'output_dir: {self.output_dir}')
        os.makedirs(self.output_dir, exist_ok=True)
        keypoints_accuracy = []
        lang_keypoints_accuracy = []
        for i, data in enumerate(val_dataset):
            image = data['images'][0]
            image = load_image(image['bytes'] or image['path'])
            image.save(self.output_dir + f'/{i}.png')
            gt, response = self.infer_stream(self.engine, InferRequest(**data))
            print('-' * 50)
            if self.args.calculate_accuracy != 'not':
                gt_step_lang_goal, gt_keypoints = extract_step_lang_keypoint(self.args, gt)
                step_lang_goal, keypoints = extract_step_lang_keypoint(self.args, response)
                if self.args.calculate_accuracy == 'keypoints':
                    if len(keypoints) != 6:
                        keypoints_accuracy.append(0.)
                    else:
                        error_pixel = np.max(np.abs(np.array(gt_keypoints)-np.array(keypoints)))
                        keypoints_accuracy.append(0. if error_pixel > 5 else 1.)
                    if len(keypoints_accuracy) % 10 == 0:
                        print('!' * 25)
                        print(f'the accuracy average over {len(keypoints_accuracy)} samples is'
                              f' {sum(keypoints_accuracy)/len(keypoints_accuracy)}')
                        print('!' * 25)
                else:
                    # TODO: implement the accuracy calculation for step lang goal and keypoints
                    continue



if __name__ == '__main__':
    # Create argument parser
    parser = argparse.ArgumentParser(description="args for evaluating finetuned VLM")

    # Define arguments
    parser.add_argument("--model_ckpt", type=str, required=True)
    parser.add_argument("--val", action="store_true", default=False)
    parser.add_argument("--calculate_accuracy", type=str, default='not',
                        choices=['not', 'keypoints', 'lang_keypoints'])

    # Parse arguments
    args = parser.parse_args()

    eval_module = GeneralEvaluator(args)
    eval_module.eval()