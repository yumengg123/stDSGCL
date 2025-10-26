
import torch
import pandas as pd
import numpy as np
import scanpy as sc
import matplotlib.pyplot as plt
import os
import sys
import csv
# from sklearn.metrics.cluster import adjusted_rand_score
from sklearn import metrics
from MVGRLST import MVGRLST
import tool.file_tool as ft

# D:\software\R-4.0.3
# the location of R (used for the mclust clustering)

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

def cluster_evaluation(real_y, pre_y):
    ari_score = metrics.adjusted_rand_score(real_y, pre_y)
    ami_score = metrics.adjusted_mutual_info_score(real_y, pre_y)
    nmi_score = metrics.normalized_mutual_info_score(real_y, pre_y)
    fmi_score = metrics.fowlkes_mallows_score(real_y, pre_y)
    return ari_score, ami_score, nmi_score, fmi_score

def run(data_name,dataset_name, num_cluster,
        image_path, log_path,
        date,
        seed=2022,
        return_adata=False):
    adata = sc.read('/root/autodl-fs/Data/STARmap/STARmap_20180505_BY3_1k.h5ad')
    # define model
    #adata = MVGRLST.train(adata, device=device, random_seed=seed)
    # define model
    model = MVGRLST.MVGRLST(adata, device=device, random_seed=seed,sample_size = 200)

    # train model
    adata = model.train()

    # set radius to specify the number of neighbors considered during refinement
    radius = 50

    tool = 'mclust'  # mclust, leiden, and louvain

    # clustering
    from MVGRLST.utils import clustering

    if tool == 'mclust':
        clustering(adata, num_cluster, radius=radius, method=tool,
                   refinement=False)  # For DLPFC dataset, we use optional refinement step.
    elif tool in ['leiden', 'louvain']:
        clustering(adata, num_cluster, radius=radius, method=tool, start=0.1, end=2.0, increment=0.01, refinement=False)

    # add ground_truth
    adata.obs['ground_truth'] = adata.obs['label']

    ari_score, ami_score, nmi_score, fmi_score = cluster_evaluation(adata.obs['ground_truth'], adata.obs['domain'])
    print('Adjusted rand index = %.2f' % ari_score)

    if return_adata:
        return adata, ari_score
    
    st_image_path = 'figures/spatial/{}/{}'.format(data_name, date)

    # creating st_image folder
    if os.path.exists(st_image_path):
        pass
    else:
        ft.mkdir(st_image_path)

    # visualization
    st_image_name = "/{}/{}/MVGRLST_seed={}_ari={:.4f}_pre.png".format(
        data_name,
        date,
        seed,
        ari_score)   
    plt.rcParams["figure.figsize"] = (4, 2)
    sc.pl.embedding(adata, basis="spatial",save=st_image_name, color='domain', s=20, show=False)

    # write out data

    # output block
    metrics_name_list = ['ARI', "AMI", "NMI", "FMI"]
    metrics_list = [ari_score, ami_score, nmi_score, fmi_score]
    dataset_name_list = [data_name] * len(metrics_name_list)

    clustering_name_list = ["MVGRLST"] * len(metrics_name_list)

    seed_list = [seed] * len(metrics_name_list)

    data_block = zip(dataset_name_list,
                     clustering_name_list,
                     metrics_name_list,
                     metrics_list,
                     seed_list)

    if os.path.exists('{}/result-{}.csv'.format(log_path, date)):

        with open('{}/result-{}.csv'.format(log_path, date), 'a', newline='') as f:
            writer = csv.writer(f)
            for item in data_block:
                writer.writerow(item)

            print("结果写入成功...")
            print('\n')

    else:
        with open('{}/result-{}.csv'.format(log_path, date), 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(["dataset",
                             'clustering_name',
                             'metrics_name',
                             "metrics",
                             'seed'])

            print("表头创建成功...")
            for item in data_block:
                writer.writerow(item)
            print("结果写入成功...")