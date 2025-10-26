import torch
from .preprocess import compute_ppr, preprocess_diff, preprocess_adj, preprocess_adj_sparse, preprocess, construct_interaction, construct_interaction_KNN, add_contrastive_label, get_feature, permutation, fix_seed
import time
import random
import numpy as np
from .model import Model
from tqdm import tqdm
from torch import nn
import torch.nn.functional as F
from scipy.sparse.csc import csc_matrix
from scipy.sparse.csr import csr_matrix
import pandas as pd
    
class MVGRLST():
    def __init__(self, 
        adata,
        device= torch.device('cpu'),
        learning_rate=0.001,
        learning_rate_sc = 0.01,
        weight_decay=0.00, 
        random_seed = 41,
        alpha = 1,
        beta = 10,
        dim_input=3000,
        dim_output=64,
        epochs=600,
        sample_size = 2000,
        batch_size = 1,
        sparse = False
        ):
        self.adata = adata.copy()
        self.device = device
        self.learning_rate=learning_rate
        self.learning_rate_sc = learning_rate_sc
        self.weight_decay=weight_decay
        self.epochs=epochs
        self.random_seed = random_seed
        self.alpha = alpha
        self.beta = beta
        self.sample_size = sample_size
        self.batch_size = batch_size
        self.sparse = sparse
        
        fix_seed(self.random_seed)
        
        if 'highly_variable' not in adata.var.keys():
            preprocess(self.adata)
        
        if 'adj' not in adata.obsm.keys(): 
            construct_interaction(self.adata)
            compute_ppr(self.adata, 0.2)     
           
        if 'feat' not in adata.obsm.keys():
            get_feature(self.adata)
        
        self.features = torch.FloatTensor(self.adata.obsm['feat'].copy()).to(self.device)
        self.adj = self.adata.obsm['adj']
        self.diff = self.adata.obsm['diff']
    
        self.dim_input = self.features.shape[1]
        self.dim_output = dim_output
        

        self.diff = preprocess_diff(self.diff, self.adj)
        self.diff = torch.FloatTensor(self.diff).to(self.device)
        self.adj = preprocess_adj(self.adj)
        self.adj = torch.FloatTensor(self.adj).to(self.device)
        
            
    def train(self):
        self.model = Model(self.dim_input, self.dim_output).to(self.device)
        self.loss_CSL = nn.BCEWithLogitsLoss()
    
        self.optimizer = torch.optim.Adam(self.model.parameters(), self.learning_rate, 
                                          weight_decay=self.weight_decay)
                    
           #设置标签
        self.lbl_1 = torch.ones(self.batch_size, self.sample_size * 2)
        self.lbl_2 = torch.zeros(self.batch_size, self.sample_size * 2)
        self.lbl = torch.cat((self.lbl_1, self.lbl_2), 1)
        self.lbl = torch.FloatTensor(self.lbl).to(self.device)
        
        print('开始训练 ST data...')
        self.model.train()
        
        for epoch in tqdm(range(self.epochs)): 
            self.model.train()
            self.idx = np.random.randint(0, self.adj.shape[-1] - self.sample_size + 1, self.batch_size)
            self.ba, self.bd, self.bf = [], [], []
            for i in self.idx:
                self.ba.append(self.adj[i: i + self.sample_size, i: i + self.sample_size])
                self.bd.append(self.diff[i: i + self.sample_size, i: i + self.sample_size])
                self.bf.append(self.features[i: i + self.sample_size])

            self.ba = torch.stack(self.ba).reshape(self.batch_size, self.sample_size, self.sample_size)
            self.bd = torch.stack(self.bd).reshape(self.batch_size, self.sample_size, self.sample_size)
            self.bf = torch.stack(self.bf).reshape(self.batch_size, self.sample_size, self.dim_input)
              
            self.ids = np.random.permutation(self.sample_size)
            self.shuf_fts = self.bf[:, self.ids, :]
            
            self.ret, self.recon_h1, self.recon_h2 = self.model(self.bf, self.shuf_fts, self.ba, self.bd, self.sparse, None, None, None)
            
            self.loss_sl = self.loss_CSL(self.ret, self.lbl)
            self.loss_feat_1 = F.mse_loss(self.bf, self.recon_h1)
            self.loss_feat_2 = F.mse_loss(self.bf, self.recon_h2)
            
            loss =  self.alpha*self.loss_sl + self.beta*(self.loss_feat_1 + self.loss_feat_2)

            self.optimizer.zero_grad()
            loss.backward() 
            self.optimizer.step()
        
        print("Optimization finished for ST data!")
        
        
        #  adj 已经是 PyTorch 张量 (tensor) 类型
        # 添加一个新维度作为第一维
        self.features = self.features.unsqueeze(0)
        self.adj = self.adj.unsqueeze(0)
        self.diff = self.diff.unsqueeze(0)
  
        with torch.no_grad():
            self.model.eval()
            self.emb_rec = self.model.embed(self.features, self.adj, self.diff, self.sparse, None)[0].squeeze().detach().cpu().numpy()
            self.adata.obsm['emb'] = self.emb_rec
                
            return self.adata
         
