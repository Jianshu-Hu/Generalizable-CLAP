## High-Level module data preparation

To finetune a VLM with robot data, we need to first prepare the training data from the robot trajectories.
We can either run the scripts for generating all data for one dataset
### RLBench
```
bash scripts/prepare_rlbench_keypoints_data.sh
```
### Colosseum
```
bash scripts/prepare_colosseum_keypoints_data.sh
```
### Single task
or run the command line below for one single task.
- **Step 1:** Prepare training data.
  ```
  python keypoint_predictor/prepare_keypoint_data.py --task_name $task --sampling_method 4 --cot 6
  ```
- **Step 2:** Prepare validation data.
  ```
  python keypoint_predictor/prepare_keypoint_data.py --task_name $task --sampling_method 2 --cot 6 --aug_num 3 --prepare_val
  ```
Note: here are the brief illustrations for the arguments. Check the file `keypoint_predictor/prepare_keypoint_data.py` for more details. 
- sampling_method: the way of choosing frames from robot trajectories as training data
- cot: the way to format the training data
- aug_num: number of augmented data
  