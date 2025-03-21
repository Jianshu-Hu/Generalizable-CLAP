import os
from IPython.display import display
import base64
import pickle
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
        self.args = args
        # model
        last_model_checkpoint = 'saved_ckpts/' + args.model_ckpt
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
            # train high level language planner
            self.dataset = [
                config.DATA_DIR + '/train/'+ args.task_name + f'/lang_plan_lang_level_{args.lang_level}.jsonl']
            logger.info(f'eval high level language planner')
        elif args.data_name == 'keypoints':
            # train middle level keypoint predictor
            self.dataset = [
                config.DATA_DIR + '/train/' + args.task_name +
                f'/keypoints_lang_level_{args.lang_level}/' + 'keypoints.jsonl']
            logger.info(f'eval middle level keypoint predictor')

    # Streaming inference and save images from the validation set.
    # The batch processing code can be found here: https://github.com/modelscope/ms-swift/blob/main/examples/infer/demo_mllm.py
    def infer_stream(self, engine: InferEngine, infer_request: InferRequest):
        request_config = RequestConfig(max_tokens=self.max_new_tokens, temperature=self.temperature, stream=self.stream)
        gen_list = engine.infer([infer_request], request_config)
        query = infer_request.messages[0]['content']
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
    parser.add_argument("--task_name", type=str, default='stack_cups')
    parser.add_argument("--model_ckpt", type=str, required=True)
    parser.add_argument("--data_name", type=str, choices=['language_plan', 'keypoints'])
    parser.add_argument("--lang_level", type=int, default=0)

    # Parse arguments
    args = parser.parse_args()

    eval_module = GeneralEvaluator(args)
    eval_module.eval()