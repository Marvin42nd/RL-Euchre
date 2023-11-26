# -*- coding: utf-8 -*-
"""
Created on Sun Nov 26 03:33:08 2023

@author: saad_
"""
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import os


#path = 'C:/Users/saad_/OneDrive/Desktop/Euchre Latest/rl-euchre/testing/random_trained'
def plotter(path):    
    files_at_path = os.listdir(path)
    xlsx_files = [file for file in files_at_path if file.endswith('.xlsx')]
    Data = {}
    
    for i,z in zip(xlsx_files, np.arange(1, len(xlsx_files) + 1)):
        data_frame = pd.read_excel(f'{path}/{i}')
        Data[f'Data{z}'] = data_frame
        condition1 = "ax[0].plot(np.arange(len(Data['{}']['winrate'].values)), Data['{}']['winrate'].values, label='{}')"
        condition2 = "ax[1].plot(np.arange(len(Data['{}']['lossavg'].values)), Data['{}']['lossavg'].values, label='{}')"
        fig, ax = plt.subplots(2,1, figsize=(10,10))
        #ax[0].plot(trainep, trainstats['winrate'])
        for data,name in zip(Data,xlsx_files):
            command = condition1.format(data, data, name.split()[-1][:-5])
            eval(command)
        ax[0].set_title('Winrates',size=18,weight='bold')
        ax[0].set_xlabel('Episode',size=12,weight='bold')
        ax[0].set_ylabel('Winrate (%)',size=12,weight='bold')
        ax[0].set_yticks(np.arange(0, 110, 10))
        ax[0].grid(visible=True)
        ax[0].legend(prop={'size':13,'weight':'bold'})
        for data,name in zip(Data,xlsx_files): 
            command = condition2.format(data, data, name.split()[-1][:-5])
            eval(command)
        #ax[1].plot(trainep, trainstats['lossavg'])
        ax[1].set_title('Loss Pts Average',size=18,weight='bold')
        ax[1].set_xlabel('Episode',size=12,weight='bold')
        ax[1].set_ylabel('Avg Points in Lost Games',size=12,weight='bold')
        ax[1].set_yticks(np.arange(0, 11, 1))
        ax[1].grid(visible=True)
        ax[1].legend(prop={'size':13,'weight':'bold'})
        fig.tight_layout()
        plt.savefig(path+'.png') 
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    