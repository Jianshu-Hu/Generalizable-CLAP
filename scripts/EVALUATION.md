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
┃   ┣━━ 📂 high_level_gembench/
┃   ┃   ├── 📄 local_args.json    # Training configuration
┃   ┃   └── 📂 checkpoint-best/   # Best model weights
┃   ┗━━ 📂 low_level_gembench/
┃       ├── 📄 config.yaml        # Model configuration
┃       └── 📄 model_last.pth     # Last checkpoint
```
## Pre-trained ckpts
Download the models and put the folder under saved_ckpts.
(TODO: upload models)

And the corresponding command line for evaluating the models with gembench:
```
python eval_rlbench.py --tasks all --keypoint_model_ckpt high_level_gembench/checkpoint-best --policy_model_ckpt low_level_gembench/model_last.pth
```

## Your trained models
The default saving directory for the high-level keypoint models is `output/`.

The default saving directory for the low-level policies is `runs/`.

You need to move the saved models to `saved_ckpts` and follow the folder structure before running the evaluation.