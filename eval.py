import os
from IPython.display import display
import base64
import pickle
import argparse
os.environ['CUDA_VISIBLE_DEVICES'] = '0'

from swift.llm import (
    InferEngine, InferRequest, PtEngine, RequestConfig, get_template, load_dataset, load_image
)
from swift.utils import get_model_parameter_info, get_logger, seed_everything
logger = get_logger()
seed_everything(42)

class Evaluator():
    def __init__(self, args):
        self.args = args
        # model
        last_model_checkpoint = 'saved_ckpts/' + args.model_ckpt
        self.output_dir = last_model_checkpoint + 'eval_results'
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
        dataset = [args.high_level_path+args.task_name+'/data.jsonl']
        data_seed = 42
        split_dataset_ratio = 0.01
        num_proc = 4
        strict = False
        # Due to the data_seed setting, the validation set here is the same as the validation set used during training.
        _, self.val_dataset = load_dataset(dataset, split_dataset_ratio=split_dataset_ratio, num_proc=num_proc,
                                      strict=strict, seed=data_seed)
        self.val_dataset = self.val_dataset.select(range(10))  # Take the first 10 items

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
        print(f'output_dir: {self.output_dir}')
        os.makedirs(self.output_dir, exist_ok=True)
        for i, data in enumerate(self.val_dataset):
            image = data['images'][0]
            image = load_image(image['bytes'] or image['path'])
            image.save(self.output_dir + f'/{i}.png')
            # display(image)
            self.infer_stream(self.engine, InferRequest(**data))
            print('-' * 50)

    def eval_with_single_prompt(self):
        episode_idx = 1
        data_path = f'{self.args.high_level_path}stack_cups/all_variations/episodes/episode{episode_idx}'
        print(f'eval with data in {data_path}')
        varation_descs_pkl_file = os.path.join(
            data_path, 'variation_descriptions.pkl'
        )
        with open(varation_descs_pkl_file, "rb") as f:
            descs = pickle.load(f)
        for img_idx in range(0, len(os.listdir(data_path+'/front_rgb')), 5):
            print(f'analyze img {img_idx}')
            with open(data_path+f'/front_rgb/{img_idx}.png', "rb") as img_file:
                img_bytes = base64.b64encode(img_file.read()).decode("utf-8")
            # single_data = {'messages':[{'role':'user',
            #                            'content':'<image>What is the current step for solving the task: '+descs[1]+'?'},
            #                           {'role':'assistant',
            #                            'content':'The arm stack the green cup onto the magenta cup.'}],
            #                'images':[{'bytes': None,
            #                           'path':data_path+f'/front_rgb/{img_idx}.png'}]}
            single_data = {'messages':[{'role':'user',
                                       'content':'<image>What is the current step for solving the task: '+descs[1]+'?'},
                                      {'role':'assistant',
                                       'content':'The arm stack the green cup onto the magenta cup.'}],
                           'images':[{'bytes': img_bytes,
                                      'path': None}]}

            self.infer_stream(self.engine, InferRequest(**single_data))
            print('-' * 50)



if __name__ == '__main__':
    # Create argument parser
    parser = argparse.ArgumentParser(description="args for evaluating finetuned VLM")

    # Define two arguments
    parser.add_argument("--high_level_path", type=str,
                        default='/bd_byta6000i0/users/jhu/pvr-generalization/RVT/rvt/data/train/')
    parser.add_argument("--task_name", type=str, default='stack_cups')
    parser.add_argument("--model_ckpt", type=str, required=True)

    # Parse arguments
    args = parser.parse_args()

    eval_module = Evaluator(args)
    # eval_module.eval()
    eval_module.eval_with_single_prompt()