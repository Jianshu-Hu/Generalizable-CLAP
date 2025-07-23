# import some libraries
import os
import argparse
import json
os.environ['CUDA_VISIBLE_DEVICES'] = '0'

from swift.llm import (
    get_model_tokenizer, load_dataset, get_template, EncodePreprocessor, get_model_arch,
    get_multimodal_target_regex, LazyLLMDataset
)
from swift.utils import get_logger, find_all_linears, get_model_parameter_info, plot_images, seed_everything
from swift.tuners import Swift, LoraConfig
from swift.trainers import Seq2SeqTrainer, Seq2SeqTrainingArguments
import config

from utils.vlm_utils import dataset_name
from utils.rvt_utils import RLBENCH_TASKS, COLOSSEUM_RLBENCH_TASKS, GEMBENCH_TASKS

logger = get_logger()
seed_everything(42)

class Trainer():
    def __init__(self, args):
        # Hyperparameters for training
        # model
        self.model_id_or_path = 'Qwen/Qwen2.5-VL-3B-Instruct'  # model_id or model_path
        self.system = 'You are a helpful assistant.'
        if args.tag != '':
            output_dir = 'output/' + args.tag
        else:
            output_dir = 'output'

        self.data_seed = 42
        # self.dataset = ['AI-ModelScope/coco#20000']
        self.dataset = []
        self.val_dataset = []
        if len(args.task_name) == 1 and args.task_name[0] == 'rlbench':
            args.task_name = RLBENCH_TASKS
        if len(args.task_name) == 1 and args.task_name[0] == 'colosseum':
            args.task_name = COLOSSEUM_RLBENCH_TASKS
        if len(args.task_name) == 1 and args.task_name[0] == 'gembench':
            args.task_name = GEMBENCH_TASKS

        args_dict = vars(args)
        for task_var in args.task_name:
            _task, _var = task_var.split('+')
            args_dict['task_variation'] = _var
            updated_args = argparse.Namespace(**args_dict)
            data_path = dataset_name(config.DATA_DIR, _task, updated_args)
            if data_path.endswith('/'):
                data_path += 'keypoints.jsonl'
            if not os.path.exists(data_path):
                raise ValueError(f'{data_path} does not exist')
            self.dataset.append(data_path)

            val_data_path = dataset_name(config.DATA_DIR, _task, args, val=True)
            if val_data_path.endswith('/'):
                val_data_path += 'keypoints.jsonl'

            if os.path.exists(val_data_path):
                self.val_dataset.append(val_data_path)
            else:
                print(f'expected validation data in {val_data_path} does not exist.')

        if args.include_lang_plan is not None:
            self.dataset.append(f'utils/language_plan/{args.include_lang_plan}_lang_plan.jsonl')
            print(f'include the language plans for all tasks in {args.include_lang_plan} to the training data.')

        logger.info(f'train data at: {self.dataset}')
        if len(self.val_dataset) == len(self.dataset):
            logger.info(f'validate data at: {self.val_dataset}')
        elif args.include_lang_plan and (len(self.val_dataset) == len(self.dataset)-1):
            # we do not provide validation data for language plan
            logger.info(f'validate data at: {self.val_dataset}')
        else:
            logger.info(f'We only have val data in {self.val_dataset}')
            logger.info('The number of available val_dataset does not match the number of train_dataset.'
                        ' Use a partition of train_dataset as val_dataset')
            self.val_dataset = []
        if not args.only_save_args:
            # lora
            self.lora_rank = 8
            self.lora_alpha = 32
            self.freeze_llm = False
            self.freeze_vit = False
            self.freeze_aligner = True

            self._create_model_and_dataset()

            # training_args
            self.training_args = Seq2SeqTrainingArguments(
                output_dir=output_dir,
                learning_rate=args.lr,
                per_device_train_batch_size=4,
                per_device_eval_batch_size=1,
                gradient_checkpointing=True,
                weight_decay=0.1,
                lr_scheduler_type='cosine',
                warmup_ratio=0.05,
                report_to=['tensorboard'],
                logging_first_step=True,
                save_strategy='steps',
                save_steps=args.eval_save_steps,
                eval_strategy='steps',
                eval_steps=args.eval_save_steps,
                gradient_accumulation_steps=16,
                num_train_epochs=args.epochs,
                metric_for_best_model='loss',
                save_total_limit=10,
                logging_steps=10,
                dataloader_num_workers=4,
                data_seed=self.data_seed,
            )

        self.output_dir = os.path.abspath(os.path.expanduser(output_dir))
        logger.info(f'output_dir: {self.output_dir}')

        # Convert the Namespace object to a dictionary
        args_dict = vars(args)

        # Save to a JSON file
        os.makedirs(self.output_dir, exist_ok=True)
        with open(self.output_dir+'/local_args.json', 'w') as f:
            json.dump(args_dict, f, indent=4)

    def _create_model_and_dataset(self):
        ########## --------------------------model-------------------------- ##########
        # Obtain the model and template, and add a trainable Lora layer on the model.
        self.model, tokenizer = get_model_tokenizer(self.model_id_or_path, use_hf=True)
        logger.info(f'model_info: {self.model.model_info}')
        self.template = get_template(self.model.model_meta.template, tokenizer, default_system=self.system)
        self.template.set_mode('train')
        if self.template.use_model:
            self.template.model = self.model

        target_modules = get_multimodal_target_regex(self.model, freeze_llm=self.freeze_llm, freeze_vit=self.freeze_vit,
                                                     freeze_aligner=self.freeze_aligner)
        lora_config = LoraConfig(task_type='CAUSAL_LM', r=self.lora_rank, lora_alpha=self.lora_alpha,
                                 target_modules=target_modules)
        self.model = Swift.prepare_model(self.model, lora_config)
        logger.info(f'lora_config: {lora_config}')

        # Print model structure and trainable parameters.
        logger.info(f'model: {self.model}')
        model_parameter_info = get_model_parameter_info(self.model)
        logger.info(f'model_parameter_info: {model_parameter_info}')

        ########## --------------------------dataset-------------------------- ##########

        # dataset
        if len(self.val_dataset) == 0:
            # split the train set into training and validation set
            split_dataset_ratio = 0.01  # Split validation set
        else:
            # use the pre-generated validation set
            split_dataset_ratio = 0.00  # Split validation set
        num_proc = 4  # The number of processes for data loading.
        # The following two parameters are used to override the placeholders in the self-cognition dataset.
        # model_name = ['小黄', 'Xiao Huang']  # The Chinese name and English name of the model
        # model_author = ['魔搭', 'ModelScope']  # The Chinese name and English name of the model author

        # Download and load the dataset, split it into a training set and a validation set,
        # and encode the text data into tokens.
        if len(self.val_dataset) == 0:
            self.train_dataset, self.eval_dataset = load_dataset(self.dataset, split_dataset_ratio=split_dataset_ratio,
                                                                num_proc=num_proc, seed=self.data_seed)
        else:
            self.train_dataset, _ = load_dataset(self.dataset, split_dataset_ratio=split_dataset_ratio,
                                                                num_proc=num_proc, seed=self.data_seed)
            _, self.eval_dataset = load_dataset(self.val_dataset, split_dataset_ratio=1.0,
                                                                num_proc=num_proc, seed=self.data_seed)

        logger.info(f'train_dataset: {self.train_dataset}')
        logger.info(f'eval_dataset: {self.eval_dataset}')
        logger.info(f'train_dataset[0]: {self.train_dataset[0]}')

        self.train_dataset = LazyLLMDataset(self.train_dataset, self.template.encode, random_state=self.data_seed)
        self.eval_dataset = LazyLLMDataset(self.eval_dataset, self.template.encode, random_state=self.data_seed)
        logger.info(f'encoded_train_dataset[0]: {self.train_dataset[0]}')

        # Print a sample
        self.template.print_inputs(self.train_dataset[0])

    def train(self):
        # Get the trainer and start the training.
        self.model.enable_input_require_grads()  # Compatible with gradient checkpointing
        trainer = Seq2SeqTrainer(
            model=self.model,
            args=self.training_args,
            data_collator=self.template.data_collator,
            train_dataset=self.train_dataset,
            eval_dataset=self.eval_dataset,
            template=self.template,
        )
        trainer.train()

        last_model_checkpoint = trainer.state.last_model_checkpoint
        logger.info(f'last_model_checkpoint: {last_model_checkpoint}')

        # Visualize the training loss.
        # You can also use the TensorBoard visualization interface during training by entering
        # `tensorboard --logdir '{output_dir}/runs'` at the command line.
        images_dir = os.path.join(self.output_dir, 'images')
        logger.info(f'images_dir: {images_dir}')
        plot_images(images_dir, self.training_args.logging_dir, ['train/loss'], 0.9)  # save images

        # Read and display the image.
        # The light yellow line represents the actual loss value,
        # while the yellow line represents the loss value smoothed with a smoothing factor of 0.9.
        # image = Image.open(os.path.join(images_dir, 'train_loss.png'))
        # display(image)

if __name__ == '__main__':
    # Create argument parser
    parser = argparse.ArgumentParser(description="args for finetuning VLM")

    # Define arguments
    parser.add_argument("--tag", type=str, default='test')
    parser.add_argument('--task_name', nargs='+',
                        default=['push_button+0', 'push_button+3'])
    parser.add_argument("--data_type", type=str, default='lang_keypoints',
                        choices=['lang_plan', 'multi_view_lang_plan', 'keypoints', 'lang_keypoints'])
    parser.add_argument("--only_save_args", action='store_true', default=False)
    parser.add_argument("--num_episodes", type=int, default=100)

    parser.add_argument("--lang_level", type=int, default=1)
    parser.add_argument("--cot", type=int, default=1)
    parser.add_argument("--sampling_method", type=int, default=4)
    parser.add_argument("--aug_num", type=int, default=0)
    parser.add_argument("--lang_aug", action='store_true', default=False)
    parser.add_argument("--include_lang_plan", type=str, default=None,
                        choices=[None, 'rlbench', 'colosseum', 'gembench', 'real_exp'])

    # training-related config
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--lr', type=float, default=0.0001)
    parser.add_argument('--eval_save_steps', type=int, default=500)



    # Parse arguments
    args = parser.parse_args()

    trainer = Trainer(args)
    if not args.only_save_args:
        trainer.train()
