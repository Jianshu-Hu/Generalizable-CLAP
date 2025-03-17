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


import cv2
import numpy as np
import matplotlib.pyplot as plt
import os


def overlay_heatmap(image: np.ndarray, heatmap: np.ndarray, alpha=.3, colormap=cv2.COLORMAP_JET) -> np.ndarray:
    """
    Overlay a heatmap onto an image.

    :param image: Input image as a NumPy array (H, W, 3).
    :param heatmap: Heatmap as a NumPy array (H, W), values should be normalized.
    :param alpha: Blending ratio (0 = only image, 1 = only heatmap).
    :param colormap: OpenCV colormap for heatmap.
    :return: Blended image with heatmap.
    """

    # Normalize heatmap to 0-255 and convert to uint8
    image = (image*255.0).astype(np.uint8)
    heatmap = cv2.normalize(heatmap, None, 0, 255, cv2.NORM_MINMAX)
    heatmap = heatmap.astype(np.uint8)

    # Apply colormap to heatmap
    heatmap_colored = cv2.applyColorMap(heatmap, colormap)

    # Ensure lowest values (0) map to black
    # heatmap_colored[heatmap == 0] = image[heatmap==0]

    # Resize heatmap to match image size
    heatmap_colored = cv2.resize(heatmap_colored, (image.shape[1], image.shape[0]))

    # Blend heatmap with the original image
    overlay = cv2.addWeighted(image, 1 - alpha, heatmap_colored, alpha, 0)

    return overlay


# Example Usage
sample = 145
image = (np.load(f'test/img_{sample}.npy'))
bs = image.shape[0]
img_size = image.shape[3]
heatmap_data = np.load(f'test/action_trans_{sample}.npy')

overlay_imgs = []
for view in range(3):
    image_current = image[0, view, 3:6].transpose(1, 2, 0)
    heatmap_data_current = np.resize(
        heatmap_data.transpose(0, 2, 1)[0, view, :],
        [img_size, img_size])

    # Generate heatmap
    overlayed_image = overlay_heatmap(image_current, heatmap_data_current)
    overlay_imgs.append(overlayed_image)

# Plot three overlay images in a single figure
fig, axes = plt.subplots(1, 3, figsize=(12, 4))

for i, ax in enumerate(axes):
    ax.imshow(overlay_imgs[i])
    ax.set_title(f"View {i+1}")
    ax.axis("off")

plt.tight_layout()
plt.show()

# class Evaluator():
#     def __init__(self, args):
#         self.args = args
#         # model
#         last_model_checkpoint = 'saved_ckpts/' + args.model_ckpt
#         self.output_dir = last_model_checkpoint + 'eval_results'
#         model_id_or_path = 'Qwen/Qwen2.5-VL-3B-Instruct'
#         system = 'You are a helpful assistant.'
#         infer_backend = 'pt'
#
#         # generation_config
#         self.max_new_tokens = 512
#         self.temperature = 0
#         self.stream = True
#
#         # Get model and template, and load LoRA weights.
#         self.engine = PtEngine(model_id_or_path, adapters=[last_model_checkpoint])
#         template = get_template(self.engine.model_meta.template, self.engine.tokenizer, default_system=system)
#         # The default mode of the template is 'pt', so there is no need to make any changes.
#         # template.set_mode('pt')
#
#         model_parameter_info = get_model_parameter_info(self.engine.model)
#         logger.info(f'model_parameter_info: {model_parameter_info}')
#
#     # Streaming inference and save images from the validation set.
#     # The batch processing code can be found here: https://github.com/modelscope/ms-swift/blob/main/examples/infer/demo_mllm.py
#     def infer_stream(self, engine: InferEngine, infer_request: InferRequest):
#         request_config = RequestConfig(max_tokens=self.max_new_tokens, temperature=self.temperature, stream=self.stream)
#         gen_list = engine.infer([infer_request], request_config)
#         query = infer_request.messages[0]['content']
#         print(f'query: {query}\nresponse: ', end='')
#         response = ''
#         for resp in gen_list[0]:
#             if resp is None:
#                 continue
#             delta = resp.choices[0].delta.content
#             response += delta
#             print(delta, end='', flush=True)
#         print()
#         return response
#
#     def eval(self):
#         # dataset
#         dataset = [args.high_level_path+args.task_name+'/data.jsonl']
#         data_seed = 42
#         split_dataset_ratio = 0.01
#         num_proc = 4
#         strict = False
#         # Due to the data_seed setting, the validation set here is the same as the validation set used during training.
#         _, val_dataset = load_dataset(dataset, split_dataset_ratio=split_dataset_ratio, num_proc=num_proc,
#                                       strict=strict, seed=data_seed)
#         val_dataset = val_dataset.select(range(10))  # Take the first 10 items
#
#         print(f'output_dir: {self.output_dir}')
#         os.makedirs(self.output_dir, exist_ok=True)
#         for i, data in enumerate(val_dataset):
#             image = data['images'][0]
#             image = load_image(image['bytes'] or image['path'])
#             image.save(self.output_dir + f'/{i}.png')
#             # display(image)
#             self.infer_stream(self.engine, InferRequest(**data))
#             print('-' * 50)
#
#     def eval_with_single_prompt(self):
#         episode_idx = 1
#         data_path = f'{self.args.high_level_path}stack_cups/all_variations/episodes/episode{episode_idx}'
#         print(f'eval with data in {data_path}')
#         varation_descs_pkl_file = os.path.join(
#             data_path, 'variation_descriptions.pkl'
#         )
#         with open(varation_descs_pkl_file, "rb") as f:
#             descs = pickle.load(f)
#         for img_idx in range(0, len(os.listdir(data_path+'/front_rgb')), 5):
#             print(f'analyze img {img_idx}')
#             with open(data_path+f'/front_rgb/{img_idx}.png', "rb") as img_file:
#                 img_bytes = base64.b64encode(img_file.read()).decode("utf-8")
#             # single_data = {'messages':[{'role':'user',
#             #                            'content':'<image>What is the current step for solving the task: '+descs[1]+'?'},
#             #                           {'role':'assistant',
#             #                            'content':'The arm stack the green cup onto the magenta cup.'}],
#             #                'images':[{'bytes': None,
#             #                           'path':data_path+f'/front_rgb/{img_idx}.png'}]}
#             single_data = {'messages':[{'role':'user',
#                                        'content':'<image>What is the current step for solving the task: '+descs[1]+'?'},
#                                       {'role':'assistant',
#                                        'content':'The arm stack the green cup onto the magenta cup.'}],
#                            'images':[{'bytes': img_bytes,
#                                       'path': None}]}
#
#             self.infer_stream(self.engine, InferRequest(**single_data))
#             print('-' * 50)
#
#
#
# if __name__ == '__main__':
#     # Create argument parser
#     parser = argparse.ArgumentParser(description="args for evaluating finetuned VLM")
#
#     # Define two arguments
#     parser.add_argument("--high_level_path", type=str,
#                         default='/bd_byta6000i0/users/jhu/pvr-generalization/RVT/rvt/data/train/')
#     parser.add_argument("--task_name", type=str, default='stack_cups')
#     parser.add_argument("--model_ckpt", type=str, required=True)
#
#     # Parse arguments
#     args = parser.parse_args()
#
#     eval_module = Evaluator(args)
#     # eval_module.eval()
#     eval_module.eval_with_single_prompt()