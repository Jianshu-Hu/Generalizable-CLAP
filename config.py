import socket

current_node = socket.gethostname()
# DATA_DIR = '/bd_byt4090i1/users/jhu/VLM-finetune/data'

DATA_DIR = f'/bd_{current_node}/users/jhu/VLM-finetune-gembench/data/gembench'
COLOSSEUM_EVAL_DATA_DIR = '/bd_byta6000i0/users/jhu/VLM-finetune/data/colosseum'

VIEW_NAME = ['top', 'front', 'right']

TASK_REPLAY_STORAGE_FOLDER = f'/bd_{current_node}/users/jhu'
# TASK_REPLAY_STORAGE_FOLDER = f'/bd_{current_node}/users/jhu/replay_256'
