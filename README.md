# VLM-finetune
Finetune VLM for manipulation tasks

## Getting Started

### Install
- Tested (Recommended) Versions: Python 3.10 and CUDA 12.1. 

- **Step 1 (Optional):**
We recommend using [conda](https://docs.conda.io/en/latest/miniconda.html) and creating a virtual environment.
```
conda create --name robot-vlm python=3.10
conda activate robot-vlm
```

- **Step 2:** Install PyTorch. Make sure the PyTorch version is compatible with the CUDA version.More instructions to install PyTorch can be found [here](https://pytorch.org/).
```
pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124
```
check cuda is available with the installed torch before moving to next step.

- **Step 3:** Install PyTorch3D.
For more instructions visit [here](https://github.com/facebookresearch/pytorch3d/blob/main/INSTALL.md).
```
pip install "git+https://github.com/facebookresearch/pytorch3d.git@stable"
```

- **Step 4:** Install CoppeliaSim. PyRep requires version **4.1** of CoppeliaSim. Download and unzip CoppeliaSim: 
- [Ubuntu 16.04](https://downloads.coppeliarobotics.com/V4_1_0/CoppeliaSim_Player_V4_1_0_Ubuntu16_04.tar.xz)
- [Ubuntu 18.04](https://downloads.coppeliarobotics.com/V4_1_0/CoppeliaSim_Player_V4_1_0_Ubuntu18_04.tar.xz)
- [Ubuntu 20.04](https://downloads.coppeliarobotics.com/V4_1_0/CoppeliaSim_Player_V4_1_0_Ubuntu20_04.tar.xz)

Once you have downloaded CoppeliaSim, add the following to your *~/.bashrc* file. (__NOTE__: the 'EDIT ME' in the first line)

```
export COPPELIASIM_ROOT=<EDIT ME>/PATH/TO/COPPELIASIM/INSTALL/DIR
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$COPPELIASIM_ROOT
export QT_QPA_PLATFORM_PLUGIN_PATH=$COPPELIASIM_ROOT
export DISPLAY=:1.0
```
For headless server, use this line to replace the last line above
```
Xvfb :0 -screen 0 1024x768x24 +extension GLX +render -noreset & export DISPLAY=:0
```
Remember to source your .bashrc (`source ~/.bashrc`) or  .zshrc (`source ~/.zshrc`) after this.

- **Step 5:** Clone the repository with the submodules using the following command.

```
git clone --recurse-submodules https://github.com/Jianshu-Hu/VLM-finetune.git && cd VLM-finetune && git submodule update --init
```

- **Step 6:** Install packages for fine-tuning VLM with [ms-swift](https://github.com/modelscope/ms-swift)
```
pip install ms-swift==3.5.2
pip install transformers==4.51.3
pip install modelscope==1.27.1
pip install peft==0.15.2
pip install trl==0.18
pip install deepspeed==0.16.9
pip install vllm==0.8.5.post1
pip install qwen_vl_utils
```

- **Step 7:** Install, required libraries such as PyRep, RLBench, YARR, Point Renderer and robot-colosseum.
```
pip install -e libs/PyRep 
pip install -e libs/RLBench 
pip install -e libs/YARR 
pip install -e libs/point-renderer
pip install -e libs/robot-colosseum-rvt/
pip install transforms3d
pip install timm
pip install bitsandbytes
pip install openai-clip
pip install pyquaternion
``` 
 
- **Step 8:** Download dataset.
    - For experiments on RLBench, we use [pre-generated dataset](https://drive.google.com/drive/folders/0B2LlLwoO3nfZfkFqMEhXWkxBdjJNNndGYl9uUDQwS1pfNkNHSzFDNGwzd1NnTmlpZXR1bVE?resourcekey=0-jRw5RaXEYRLe2W6aNrNFEQ) provided by [PerAct](https://github.com/peract/peract#download). Please download and place them under `xxx/data/xxx` where `xxx` is either `train`, `test`, or `val`. And modify `DATA_DIR` in `config.py` to match this location. 

    - Additionally, we use the same dataloader as PerAct, which is based on [YARR](https://github.com/stepjam/YARR). YARR creates a replay buffer on the fly which can increase the startup time. We provide an option to directly load the replay buffer from the disk. We recommend using the pre-generated replay buffer (98 GB) as it reduces the startup time. You can download the replay buffer for [indidual tasks](https://huggingface.co/datasets/ankgoyal/rvt/tree/main/replay). After downloading, uncompress the replay buffer(s) (for example using the command `tar -xf <task_name>.tar.xz`) and place it under `replay/replay_xxx/<task_name>` where `xxx` is either `train` or `val`. It is useful only if you want to train RVT from scratch and not needed if you want to evaluate the pre-trained model. And modify `TASK_REPLAY_STORAGE_FOLDER` in `config.py` to match the lcoation.


- **Additional notes:**
    - For headless server, if you faced issue related to qt such as `Could not find the Qt platform plugin "xcb"`, try 
    ```
    pip uninstall opencv-python opencv-python-headless
    pip install opencv-python-headless
    ```
    - If you faced issue related to libGL such as `miniconda3/envs/robot-vlm/bin/../lib/libstdc++.so.6: version GLIBCXX_3.4.30' not found`, try the following command to see if your computer already has `GLIBCXX_3.4.30` locally.
    ```
    strings /usr/lib/x86_64-linux-gnu/libstdc++.so.6 | grep GLIBCXX
    ```
    If you can see `GLIBCXX_3.4.30`, try to backup the original `libstdc++.so.6` and copy your local `libstdc++.so.6` to the conda env.
    Remember to replace the directory with your own path.
    ```
    mv miniconda3/envs/robot-vlm/lib/libstdc++.so.6 miniconda3/envs/robot-vlm/lib/libstdc++.so.6.old
    cp /usr/lib/x86_64-linux-gnu/libstdc++.so.6 miniconda3/envs/robot-vlm/lib/libstdc++.so.6
    ```
    If you can not see `GLIBCXX_3.4.30`, try to update the `libstdc++` library. 

### Train
- **High-level module:**
  - **Step 1:** Prepare training data.
      ```
      python keypoint_predictor/prepare_keypoint_data.py --task_name $task --sampling_method 4
      python keypoint_predictor/prepare_keypoint_data.py --task_name $task --sampling_method 2 --aug_num 3 --prepare_val
      ```
      replace the `$task` with the task to train.
  - **Step 2:** Train with different set of tasks (RLBench or Colosseum).
    ```
    python train.py --sampling_method 4 --lr 0.0003 --tag high_level_rlbench --task_name rlbench
    ```
    Or
    ```
    python train.py --sampling_method 4 --lr 0.0003 --tag high_level_colosseum --task_name colosseum
    ```
- **Low-level module:**
  - **Step 1:** Train with different set of tasks (RLBench or Colosseum).
    ```
    python train.py --epochs 100 --tag low_level_rlbench --tasks rlbench
    ```
    Or
    ```
    python train.py --epochs 100 --tag low_level_rlbench --tasks colosseum
    ```
### Eval
Eval with different set of tasks (RLBench or Colosseum).
```
python eval_rlbench.py --tasks all --keypoint_model_ckpt $keypoint_model --policy_model_ckpt $policy_model
```
Or
```
python eval_whole.py --eval_datafolder $task_colosseum --keypoint_model_ckpt $keypoint_model --policy_model_ckpt $policy_model
```