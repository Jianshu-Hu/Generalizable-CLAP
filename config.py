import socket

DATA_DIR = '/bd_byta6000i0/users/jhu/pvr-generalization/RVT/rvt/data'

VIEW_NAME = ['top', 'front', 'right']

current_node = socket.gethostname()
TASK_REPLAY_STORAGE_FOLDER = f'/bd_{current_node}/users/jhu/replay-VLM'