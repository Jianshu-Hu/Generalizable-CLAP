# Coarse Task Planner data preparation
There are three types of data used for pre-training.
1. Language plan dataset contains task decomposition for each task.
2. Object position dataset contains the keypoints of the object for different tasks.
3. Robot trajectories dataset contains the processed robot trajectories.

### Language Plan Dataset
This is already provided in the folder utils/language_plan created by running utils/create_lang_plan_dataset.py

### Object Position Dataset & Robot Trajectories Dataset
To finetune a VLM with robot data, we need to first process the training data using the robot trajectories. The coarse task planner takes multi-view images and a language instruction as the input and predicts the pixel positions of the 3D keypoint for next key-frame.
So we need to process the object position and 3D keypoint into pixel positions.

We can run this scripts for generating all data for one dataset
```
bash scripts/prepare_gembench_pretraining_data.sh
```

  