from transformers import AutoProcessor, AutoModelForVision2Seq
from qwen_vl_utils import process_vision_info
from PIL import Image
import torch
import os
import argparse
import pickle
import sys

sys.path.append('libs')
sys.path.append('.')
import config
from utils.peract_utils import EPISODE_FOLDER, VARIATION_DESCRIPTIONS_PKL
from peract_colab.rlbench.utils import get_stored_demo
from peract.helpers.demo_loading_utils import keypoint_discovery


def get_low_lang(args):
    # Load model and processor
    model_id = "Qwen/Qwen2.5-VL-72B-Instruct"
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForVision2Seq.from_pretrained(
        model_id, torch_dtype=torch.float16, device_map="auto"
    )

    data_path = config.DATA_DIR + '/train/' + args.task_name + '/all_variations/episodes'

    for d_idx in range(args.num_episodes):
        demo = get_stored_demo(data_path=data_path, index=d_idx)

        # get language goal from disk
        varation_descs_pkl_file = os.path.join(
            data_path, EPISODE_FOLDER % d_idx, VARIATION_DESCRIPTIONS_PKL
        )
        with open(varation_descs_pkl_file, "rb") as f:
            descs = pickle.load(f)

        # extract keypoints
        episode_keypoints = keypoint_discovery(demo)
        print(f'Load episode {d_idx}:' + descs[0] + '.')
        print('Episode keypoints: ')
        print(episode_keypoints)
        episode_keypoints.insert(0, 0)

        for idx in range(len(episode_keypoints)-1):
            image1_idx = episode_keypoints[idx]
            image2_idx = episode_keypoints[idx+1]
            print(f' step {idx}: from keypoint {image1_idx} to keypoint {image2_idx}')
            # Load multiple images
            image1 = Image.open(os.path.join(data_path, EPISODE_FOLDER % d_idx, 'front_rgb', f'{image1_idx}.png')).convert("RGB")
            image2 = Image.open(os.path.join(data_path, EPISODE_FOLDER % d_idx, 'front_rgb', f'{image2_idx}.png')).convert("RGB")
            images = [image1, image2]

            # Prompt referencing both images (use <img> to indicate image insertion)
            messages = [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "image": os.path.join(data_path, EPISODE_FOLDER % d_idx, 'front_rgb', f'{image1_idx}.png'),
                        },
                        {
                            "type": "image",
                            "image": os.path.join(data_path, EPISODE_FOLDER % d_idx, 'front_rgb', f'{image2_idx}.png'),
                        },
                        {"type": "text", "text": "Here are the two consecutive frames of solving the task: "+ descs[0]+
                                                 " What is the step between these two frames."},
                    ],
                }
            ]

            text = processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            image_inputs, video_inputs = process_vision_info(messages)
            inputs = processor(
                text=[text],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
            )
            inputs = inputs.to(model.device)

            # Inference: Generation of the output
            generated_ids = model.generate(**inputs, max_new_tokens=128)
            generated_ids_trimmed = [
                out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]
            output_text = processor.batch_decode(
                generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
            print("Qwen-VL-Instruct response:\n", output_text)


if __name__ == '__main__':
    # Create argument parser
    parser = argparse.ArgumentParser(description="args for preparing low-level language instruction")

    # Define two arguments
    parser.add_argument("--task_name", type=str, default='stack_cups')
    parser.add_argument("--num_episodes", type=int, default=5)

    # Parse arguments
    args = parser.parse_args()
    get_low_lang(args)
