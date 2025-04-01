import os
from IPython.display import display
import base64
import pickle
import json
import argparse
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
import config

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
        if args.data_name == 'language_plan':
            # eval high level language planner
            data_path_name = f'lang_plan'
            if args.lang_level != 1:
                data_path_name += f'_lang_level_{args.lang_level}'
            if args.sampling_method != 0:
                data_path_name += f'_sampling_{args.sampling_method}'
            data_path = config.DATA_DIR + '/train/' + args.task_name + f"/{data_path_name}.jsonl"

            self.dataset = [data_path]
            logger.info(f'eval high level language planner')
        elif args.data_name == 'keypoints':
            # eval middle level keypoint predictor
            data_path_name = f'keypoints'
            if args.lang_level != 1:
                data_path_name += f'_lang_level_{args.lang_level}'
            if args.cot > 0:
                data_path_name += f'_cot_{args.cot}'
            if args.sampling_method != 0:
                data_path_name += f'_sampling_{args.sampling_method}'
            if args.aug_num > 1:
                data_path_name += f'_aug_{args.aug_num}'
            data_path = (config.DATA_DIR + '/train/' + args.task_name + f'/{data_path_name}/keypoints.jsonl')
            self.dataset = [data_path]
            logger.info(f'eval middle level keypoint predictor')

    # Streaming inference and save images from the validation set.
    # The batch processing code can be found here: https://github.com/modelscope/ms-swift/blob/main/examples/infer/demo_mllm.py
    def infer_stream(self, engine: InferEngine, infer_request: InferRequest):
        request_config = RequestConfig(max_tokens=self.max_new_tokens, temperature=self.temperature, stream=self.stream)
        gen_list = engine.infer([infer_request], request_config)
        if len(infer_request.messages) == 1:
            # without system prompt
            query = infer_request.messages[0]['content']
            print(f'query: {query}\nresponse: ', end='')
        elif len(infer_request.messages) == 2:
            # with system prompt
            system_prompt = infer_request.messages[0]['content']
            print(f'system prompt: {system_prompt}\n', end='')
            query = infer_request.messages[1]['content']
            print(f'query: {query}\nresponse: ', end='')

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
        val_dataset = val_dataset.select(range(10))  # Take the first 10 items

        print(f'output_dir: {self.output_dir}')
        os.makedirs(self.output_dir, exist_ok=True)
        for i, data in enumerate(val_dataset):
            image = data['images'][0]
            image = load_image(image['bytes'] or image['path'])
            image.save(self.output_dir + f'/{i}.png')
            # display(image)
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