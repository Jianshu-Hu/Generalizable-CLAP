# EVALUATION
Evaluate with rlbench:
```
python eval_rlbench.py --tasks all --keypoint_model_ckpt $keypoint_model --policy_model_ckpt $policy_model
```
Eval with Colosseum:
```
python eval_whole.py --eval_datafolder all --keypoint_model_ckpt $keypoint_model --policy_model_ckpt $policy_model
```

Both `keypoint_model` and `policy_model` should be put under `saved_ckpts` and follows the following folder structure.

Here is an example of the folder structure:
```
📦 VLM-finetune/                  # root
┣━━ 📂 saved_ckpts/
┃   ┣━━ 📂 high_level_rlbench/
┃   ┃   ├── 📄 local_args.json    # Training configuration
┃   ┃   └── 📂 checkpoint-best/   # Best model weights
┃   ┗━━ 📂 low_level_rlbench/
┃       ├── 📄 config.yaml        # Model configuration
┃       └── 📄 model_last.pth     # Last checkpoint
```
## Pre-trained ckpts
Download the models and put the folder under saved_ckpts.
(TODO: upload models)

And the corresponding command line for evaluating the models with rlbench:
```
python eval_rlbench.py --tasks all --keypoint_model_ckpt high_level_rlbench/checkpoint-best --policy_model_ckpt low_level_rlbench/model_last.pth
```
And the corresponding command line for evaluating the models with colosseum:
```
python eval_whole.py --eval_datafolder all --keypoint_model_ckpt high_level_rlbench/checkpoint-best --policy_model_ckpt low_level_rlbench/model_last.pth
```

## Your trained models
The default saving directory for the high-level keypoint models is `output/`.

The default saving directory for the low-level policies is `runs/`.

You need to move the saved models to `saved_ckpts` and follow the folder structure before running the evaluation.