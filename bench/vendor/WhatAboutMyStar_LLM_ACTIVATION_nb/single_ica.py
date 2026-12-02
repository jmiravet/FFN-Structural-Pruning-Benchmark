"""Celda 5 de CanICA-GPU-Vicuna-7B-test.ipynb (repo oficial WhatAboutMyStar/LLM_ACTIVATION), extraída sin cambios
a un módulo para poder importarla. Solo se añaden los imports que el notebook hace en la celda 0."""
from llmfact import LayerOutputExtractor

from llmfact.decomposition.canica import CanICA
import torch 
import queue 
from concurrent.futures  import ThreadPoolExecutor 
from tqdm import tqdm 


def z_score_signals(signals):
	if not isinstance(signals, torch.Tensor):
		raise TypeError("Input signals must be a PyTorch tensor.")

	mean = torch.mean(signals, dim=0)
	std = torch.std(signals, dim=0)

	signals = signals - mean

	eps = torch.finfo(signals.dtype).eps  # 获取当前数据类型的最小正数
	std = torch.where(std < eps, torch.tensor(1.0, dtype=signals.dtype, device=signals.device), std)

	# 归一化
	signals /= std

	return signals


import torch
import queue
from concurrent.futures  import ThreadPoolExecutor
from tqdm import tqdm
 
class SingleLayerAnalysis(LayerOutputExtractor): 
    def __init__(self, model, include_layers=["h.0.attn.c_attn"],  test=False, device='cpu'): 
        super().__init__(model, include_layers=include_layers, test=test, device=device)
        self.include_layers  = include_layers 
        self.mixing_  = None 
        self.origin_mixing_  = None
        self.normal_mixing_  = None 
 
    def fit(self, inputs, n_components=10, alpha=1.96, random_state=666,
            preprocessing=False, total_layer_num=None, method="fastica", 
            max_iter=200, n_iter=5, norm=True): 
        
        # 确定总层数 
        if total_layer_num:
            total_layer_num = total_layer_num
        else:
            total_layer_num = len(self.include_layers)  
 
        # 提取层输出
        if type(inputs) == list:
            layer_outputs = torch.cat([self.extract_layer_outputs(inp)  for inp in inputs], dim=0) 
        else: 
            layer_outputs = self.extract_layer_outputs(inputs) 
 
        if preprocessing:
            layer_outputs = z_score_signals(layer_outputs).to(torch.float64) 
 
        token_num = layer_outputs.shape[0]  
        layer_outputs = layer_outputs.reshape(token_num,  total_layer_num, -1) 
 
        # 获取GPU设备
        num_gpus = torch.cuda.device_count()  
        if num_gpus == 0:
            raise RuntimeError("No GPU available")
        max_workers = min(num_gpus, 10)
        device_ids = list(range(max_workers))
        device_queue = queue.Queue()
        for device_id in device_ids:
            device_queue.put(device_id)  
 
        # 定义处理函数 
        def process_layer(i):
            device = device_queue.get() 
            try: 
                with torch.cuda.device(device):  
                    data = layer_outputs[:, i, :].to(device) 
                    if method == "fastica": 
                        # CPU处理逻辑（略） 
                        pass 
                    else: 
                        ica = CanICA(n_components=n_components,
                                     random_state=random_state, 
                                     device=device) 
                        ica.fit(data,  max_iter=max_iter)
                        return ica.normal_mixing_ 
            finally:
                device_queue.put(device)  
 
        # 并行执行
        normal_mixing_list = []
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [executor.submit(process_layer, i) for i in range(total_layer_num)] 
            for future in tqdm(futures, total=total_layer_num, desc="Processing Layers"): 
                normal_mixing_list.append(future.result().detach().cpu()) 
 
        self.normal_mixing_  = torch.cat(normal_mixing_list,  dim=1)

        
# class SingleLayerAnalysis(LayerOutputExtractor):
#     def __init__(self, model, include_layers=["h.0.attn.c_attn"], test=False, device='cpu'):
#         super().__init__(model, include_layers=include_layers, test=test, device=device)
#         self.include_layers = include_layers
#         self.mixing_ = None
#         self.origin_mixing_ = None
#         self.normal_mixing_ = None

#     def fit(self, inputs, n_components=10, alpha=1.96, random_state=666,
#             preprocessing=False, total_layer_num=None, method="fastica",
#             max_iter=200, n_iter=5, norm=True):
#         if total_layer_num:
#             total_layer_num = total_layer_num
#         else:
#             total_layer_num = len(self.include_layers)

#         if type(inputs) == list:
#             total_layer_outputs = []
#             for inp in inputs:
#                 layer_outputs = self.extract_layer_outputs(inp)
#                 total_layer_outputs.append(layer_outputs)
#             layer_outputs = torch.cat(total_layer_outputs, dim=0)
#         else:
#             layer_outputs = self.extract_layer_outputs(inputs)

#         if preprocessing:
#             layer_outputs = z_score_signals(layer_outputs)
#             layer_outputs = layer_outputs.to(torch.float64)

#         token_num = layer_outputs.shape[0]

#         layer_outputs = layer_outputs.reshape(token_num, total_layer_num, -1)

#         # mixing_list = []
#         # origin_mixing_list = []
#         normal_mixing_list = []
#         for i in trange(total_layer_num):
#             if method == "fastica":
#                 ica = FastICA(n_components=n_components,
#                               random_state=random_state,
#                               max_iter=max_iter)
#                 ica.fit(layer_outputs[:, i, :])
#                 mixing = torch.tensor(ica.mixing_.T)
#                 # origin_mixing_list.append(mixing)

#                 mean = torch.mean(mixing, dim=1, keepdim=True)
#                 std = torch.std(mixing, dim=1, keepdim=True)

#                 normalized_matrix = (mixing - mean) / std

#                 normal_mixing_list.append(normalized_matrix)

#             else:
#                 ica = CanICA(n_components=n_components, random_state=random_state, device=self.device)
#                 ica.fit(layer_outputs[:, i, :], max_iter=max_iter)

#                 normal_mixing_list.append(ica.normal_mixing_)
                
#         self.normal_mixing_ = torch.cat(normal_mixing_list, dim=1)