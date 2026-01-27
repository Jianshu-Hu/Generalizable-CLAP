import socket

current_node = socket.gethostname()

DATA_DIR = f'/bd_{current_node}/users/jhu/VLM-finetune-gembench/data/gembench'

VIEW_NAME = ['top', 'front', 'right']

TASK_REPLAY_STORAGE_FOLDER = f'/bd_{current_node}/users/jhu'
