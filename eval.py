import os
import pickle
import json
import argparse

import numpy as np
from numba.misc.appdirs import system

os.environ['CUDA_VISIBLE_DEVICES'] = '0'
import config
from utils.vlm_utils import dataset_name

from swift.llm import (
    InferEngine, InferRequest, PtEngine, RequestConfig, get_template, load_dataset, load_image
)
from swift.utils import get_model_parameter_info, get_logger, seed_everything
logger = get_logger()
seed_everything(42)

class GeneralEvaluator():
    def __init__(self, args):
        # model
        last_model_checkpoint = 'saved_ckpts/' + args.model_ckpt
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
        self.max_new_tokens = 512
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
        for _task in args.task_name:
            data_path = dataset_name(config.DATA_DIR, _task, args)
            if data_path.endswith('/'):
                data_path += 'keypoints.jsonl'
            self.dataset.append(data_path)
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
        return response

    def eval(self):
        # dataset
        data_seed = 42
        split_dataset_ratio = 0.01
        num_proc = 4
        strict = False
        # Due to the data_seed setting, the validation set here is the same as the validation set used during training.
        _, val_dataset = load_dataset(self.dataset, split_dataset_ratio=split_dataset_ratio, num_proc=num_proc,
                                      strict=strict, seed=data_seed)
        val_dataset = val_dataset.select(np.random.randint(0, len(val_dataset), 10))  # Take the first 10 items

        print(f'output_dir: {self.output_dir}')
        os.makedirs(self.output_dir, exist_ok=True)
        for i, data in enumerate(val_dataset):
            image = data['images'][0]
            image = load_image(image['bytes'] or image['path'])
            image.save(self.output_dir + f'/{i}.png')
            self.infer_stream(self.engine, InferRequest(**data))
            print('-' * 50)



if __name__ == '__main__':
    # Create argument parser
    parser = argparse.ArgumentParser(description="args for evaluating finetuned VLM")

    # Define arguments
    parser.add_argument("--model_ckpt", type=str, required=True)

    # Parse arguments
    args = parser.parse_args()

    eval_module = GeneralEvaluator(args)
    eval_module.eval()