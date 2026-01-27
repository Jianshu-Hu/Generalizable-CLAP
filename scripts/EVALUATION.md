# EVALUATION
Evaluate with Gembench (update the model names in the following file):
```
bash scripts/eval_gembench.sh
```

Evaluate with single task:
```
python eval_gembench.py --tasks $task --keypoint_model_ckpt $keypoint_model --policy_model_ckpt $policy_model --results_folder=$results_folder
```


Both `keypoint_model` and `policy_model` should be put under `saved_ckpts` and follows the following folder structure.

Here is an example of the folder structure:
```
📦 CLAP/                  # root
┣━━ 📂 saved_ckpts/
┃   ┣━━ 📂 coarse_task_planner/
┃   ┃   ├── 📄 local_args.json    # Training configuration
┃   ┃   └── 📂 checkpoint-best/   # Best model weights
┃   ┗━━ 📂 fine_grained_policy/
┃       ├── 📄 config.yaml        # Model configuration
┃       └── 📄 model_last.pth     # Last checkpoint
```
## Pre-trained ckpts
Download the [models](https://drive.google.com/drive/folders/15USII1CjLMqwZrzd_8nipLwkP52Ji4Qk?usp=drive_link) and put the folder under saved_ckpts.

And the corresponding command line for evaluating the models with gembench:
```
bash scripts/eval_gembench.sh
```
Or evaluating the models with gembench l1 only:
```
python eval_gembench.py --tasks l1 --keypoint_model_ckpt coarse_task_planner/checkpoint-3749 --policy_model_ckpt fine_grained_policy/model_5.pth --results_folder=gembench_l1
```

## Your trained models
The default saving directory for the high-level keypoint models is `output/`.

The default saving directory for the low-level policies is `runs/`.

You need to move the saved models to `saved_ckpts` and follow the folder structure before running the evaluation.