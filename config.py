import socket

DATA_DIR = '/bd_byt4090i1/users/jhu/VLM-finetune-gembench/data/gembench'
# DATA_DIR = '/bd_byt4090i0/users/jhu/VLM-finetune/data_256'
COLOSSEUM_EVAL_DATA_DIR = '/bd_byta6000i0/users/jhu/VLM-finetune/data_256/colosseum'

VIEW_NAME = ['top', 'front', 'right']

current_node = socket.gethostname()
TASK_REPLAY_STORAGE_FOLDER = f'/bd_{current_node}/users/jhu'
# TASK_REPLAY_STORAGE_FOLDER = f'/bd_{current_node}/users/jhu/replay_256'
