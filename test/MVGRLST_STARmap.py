import numpy as np
import main_STARmap
import time
import os
import tool.file_tool as ft


this_time = int(time.time())
date = time.strftime("%m%d", time.localtime()) + "_" + str(this_time)

file_name = "STARmap_20180505_BY3_1k.h5ad"
data_name = "STARmap_20180505_BY3_1k"
num_cluster = 7

# dataset name
dataset_name = 'STARmap_20180505_BY3_1k'

# creating save path
image_path = './output/' + str(date) + '/image/' + date
log_path = './output/' + str(date) + '/log/' + date

# creating image folder
if os.path.exists(image_path):
    pass
else:
    ft.mkdir(image_path)

# creating log folder
if os.path.exists(log_path):
    pass
else:
    ft.mkdir(log_path)

seed_list = np.array(range(2000, 2020))
# seed_list = [2023]

import igraph

for seed in seed_list:
    main_STARmap.run(data_name,dataset_name, num_cluster,
             image_path=image_path, log_path=log_path,
             date=date, seed=seed)
