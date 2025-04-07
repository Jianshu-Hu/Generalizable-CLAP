import copy
import os
import sys
from PIL import Image
import base64
import pickle
import argparse
import torch
import re
os.environ['CUDA_VISIBLE_DEVICES'] = '0'

from swift.llm import (
    InferEngine, InferRequest, PtEngine, RequestConfig, get_template, load_dataset, load_image
)
from swift.utils import get_model_parameter_info, get_logger, seed_everything
logger = get_logger()
seed_everything(42)

sys.path.append('libs')
sys.path.append('utils')
sys.path.append('.')
from peract_colab.rlbench.utils import get_stored_demo
from peract.helpers.demo_loading_utils import keypoint_discovery
from language_planner.prepare_language_data import low_level_instruction, cot_reasoning
from eval import GeneralEvaluator
import mvt_utils


import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
import config

def overlay_heatmap(image: np.ndarray, heatmap: np.ndarray, alpha=1., colormap=cv2.COLORMAP_JET) -> np.ndarray:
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

    heatmap_colored[heatmap == 0] = image[heatmap==0]

    # Resize heatmap to match image size
    heatmap_colored = cv2.resize(heatmap_colored, (image.shape[1], image.shape[0]))

    # Blend heatmap with the original image
    overlay = cv2.addWeighted(image, 1 - alpha, heatmap_colored, alpha, 0)

    return overlay

class Evaluator(GeneralEvaluator):
    def __init__(self, args):
        super().__init__(args)

    def visualize(self, img_dirs,  response, episode_idx, img_idx, lang):
        if self.args.cot == 1:
            match = re.search(r"<answer>(.*?)</answer>", response, re.DOTALL)
            answer = match.group(1).strip()

            match = re.search(r"The next step is (.*?)[.]\s*", answer)
            lang = match.group(1).strip()
            numbers = list(map(int, re.findall(r'\d+', answer)))
        elif self.args.cot == 2:
            match = re.search(r"The next step is (.*?)[.]\s*", response)
            lang = match.group(1).strip()
            numbers = list(map(int, re.findall(r'\d+', response)))
        elif self.args.cot == 0:
            # Extract numbers using regex
            numbers = list(map(int, re.findall(r'\d+', response)))

        img_size = 224
        # Reshape into (N, 2) array
        coordinates = np.array(numbers).reshape(-1, 2)
        if coordinates.shape[0] != 3:
            raise ValueError('unexpected response!')
        print('transfer response to pixel positions: ')
        print(coordinates)
        action_trans = mvt_utils.generate_hm_from_pt(
            torch.from_numpy(coordinates),
            (img_size, img_size),
            sigma=1.5,
            thres_sigma_times=3,
        ).cpu().numpy()

        overlay_imgs = []
        for i in range(len(img_dirs)):
            # Load image using PIL
            image = cv2.imread(img_dirs[i])
            # Convert to NumPy array
            image_np = np.array(image)/255.0

            # Generate heatmap
            overlayed_image = overlay_heatmap(image_np, action_trans[i])
            overlay_imgs.append(overlayed_image)

        # Plot three overlay images in a single figure
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))

        for i, ax in enumerate(axes):
            ax.imshow(cv2.cvtColor(overlay_imgs[i], cv2.COLOR_BGR2RGB))
            ax.set_title(f"View {i+1}")
            ax.axis("off")
        fig.suptitle(lang)
        plt.tight_layout()

        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)
        result_dir = f"{self.output_dir}/episode_{episode_idx}_step_{img_idx}.png"
        print(f'visualization results saved to {result_dir}')
        plt.savefig(result_dir)

    def eval_with_single_prompt(self, visualize_results=True):
        episode_idx = 1
        data_path = config.DATA_DIR + '/train/' + f'{self.args.task_name}/all_variations/episodes'
        if self.args.prepare_lang:
            output_path_name = f'multi_view_lang_plan'
        else:
            output_path_name = f'keypoints'
        if self.args.lang_level != 1:
            output_path_name += f'_lang_level_{self.args.lang_level}'
        if self.args.cot > 0:
            output_path_name += f'_cot_{self.args.cot}'
        if self.args.sampling_method != 0:
            output_path_name += f'_sampling_{self.args.sampling_method}'
        if self.args.aug_num > 1:
            output_path_name += f'_aug_{self.args.aug_num}'
        output_data_path = (config.DATA_DIR + '/train/' + self.args.task_name +
                            f'/{output_path_name}/episodes/episode{episode_idx}')
        print(f'eval with data in {output_data_path}')

        demo = get_stored_demo(data_path=data_path, index=episode_idx)

        varation_descs_pkl_file = os.path.join(
            data_path, f'episode{episode_idx}', 'variation_descriptions.pkl'
        )
        with open(varation_descs_pkl_file, "rb") as f:
            descs = pickle.load(f)

        # extract keypoints
        episode_keypoints = keypoint_discovery(demo)
        print(f'Load episode {episode_idx}:' + descs[0] + '.')
        print('Episode keypoints: ')
        print(episode_keypoints)

        lang_instructions = low_level_instruction(descs[0], self.args.task_name, self.args.lang_level)

        for idx in range(0, len(os.listdir(output_data_path)), 5):
            filename = os.listdir(output_data_path)[idx]
            numbers = re.findall(r'\d+', filename)
            sample_idx, img_idx = int(numbers[0]), int(numbers[1])
            print(f'analyze sample {sample_idx}, img {img_idx}')
            current_step_idx = next((i for i, val in enumerate(episode_keypoints) if val >= img_idx), -1)

            img_list = []
            img_dirs = []
            for view in range(len(config.VIEW_NAME)):
                img_dirs.append(output_data_path+f'/{sample_idx}_{img_idx}_{config.VIEW_NAME[view]}_rgb.png')
                with open(output_data_path+f'/{sample_idx}_{img_idx}_{config.VIEW_NAME[view]}_rgb.png', "rb") as img_file:
                    img_bytes = base64.b64encode(img_file.read()).decode("utf-8")
                    img_list.append(img_bytes)
            if self.args.prepare_lang:
                print(f'gt lang response: {lang_instructions[current_step_idx]}')
                single_data = {"messages": [{"role": "user",
                                            "content": "<image><image><image> Here are the different views of"
                                                       " the scene where a robot arm trying to " + descs[0] +
                                                       ". What is the next step?"}],
                             'images':[{'bytes': img_list[view],
                                          'path': None} for view in range(len(config.VIEW_NAME))]}
            else:
                if self.args.cot == 1:
                    single_data = {"messages": [{"role": "system",
                                                "content": "A conversation between User and Assistant."
                                                           " The user asks a question, and the Assistant solves it."
                                                           " The assistant first thinks about the reasoning process"
                                                           " in the mind and then provides the user with the answer."
                                                           " The reasoning process and answer are enclosed within"
                                                           " <think> </think> and <answer> </answer> tags, respectively,"
                                                           " i.e., <think> reasoning process here </think>"
                                                           " <answer> answer here </answer>."},
                                               {"role": "user",
                                                "content": f"<image><image><image> Here are the different views of"
                                                           f" the scene where a robot arm {descs[0]}."
                                                           f" What is the next step and "
                                                           f"what are the keypoints in each view?"}],
                                   'images': [{'bytes': img_list[view],
                                               'path': None} for view in range(len(config.VIEW_NAME))]}
                elif self.args.cot == 2:
                    single_data = {"messages": [
                                               {"role": "user",
                                                "content": f"<image><image><image> Here are the different views of"
                                                           f" the scene where a robot arm {descs[0]}."
                                                           f" What is the next step and "
                                                           f"what are the keypoints in each view?"}],
                                   'images': [{'bytes': img_list[view],
                                               'path': None} for view in range(len(config.VIEW_NAME))]}
                elif self.args.cot == 0:
                    single_data = {"messages": [{"role": "user",
                                                "content": "<image><image><image> Here are the different views of"
                                                           " the scene where " + lang_instructions[current_step_idx] +
                                                           " What are the keypoints in each view?"}],
                                 'images':[{'bytes': img_list[view],
                                              'path': None} for view in range(len(config.VIEW_NAME))]}

            response = self.infer_stream(self.engine, InferRequest(**single_data))
            print('-' * 50)

            if not self.args.prepare_lang and visualize_results:
                self.visualize(img_dirs, response, episode_idx, img_idx, lang_instructions[current_step_idx])




if __name__ == '__main__':
    # Create argument parser
    parser = argparse.ArgumentParser(description="args for evaluating finetuned VLM")

    # Define arguments
    parser.add_argument("--model_ckpt", type=str, required=True)

    # Parse arguments
    args = parser.parse_args()

    eval_module = Evaluator(args)
    # eval_module.eval()
    eval_module.eval_with_single_prompt()
