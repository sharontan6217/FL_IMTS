import pandas as pd
import numpy as np
from numpy import log10, log2, exp2
import os

import experiments 
import tensorflow as tf
from experiments.data import activity_dataLoad_pt,activity_dataLoad,physionet_dataLoad,airquality_dataLoad,mimicicu_dataLoad,ecg_dataLoad,uci_dataLoad,eeg_dataLoad,climate_dataLoad,climate_dataLoad_samples,test_dataLoad,finance_dataLoad
import model
from model import brnn,brnn_centralized
from model.brnn import neuralNetwork
from model.Config_ablation_gru import fl_config
from model import federated_learning_nn
import eval
from eval import evaluation, visualize
import train
from train import impute, predict
import utils
from utils import preprocess, utils

import math
import argparse
import datetime
import random
import time
import matplotlib.pyplot as plt
from model import federated_learning_nn
import gc
print('eagerly status is {}'.format(tf.executing_eagerly()))
#tf.compat.v1.enable_eager_execution()
#print('eagerly status is {}'.format(tf.executing_eagerly()))

def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir',type=str,default='./data/kdd_2018/Beijing_historical_meo_grid.csv', help = 'directory of the original data.' )
    parser.add_argument('--graph_dir',type=str,default='./graph/bj_airquality/GRU/no_local_impute/long dataset(5000-1000)/', help = 'directory of graphs' )
    parser.add_argument('--output_dir',type=str,default='./output/bj_airquality/GRU/no_local_impute/long dataset(5000-1000)/', help = 'directory of outputs')
    parser.add_argument('--log_dir',type=str,default='./log/bj_airquality/GRU/no_local_impute/long dataset(5000-1000)/', help = 'directory of the transaction logs.' )
    parser.add_argument('--save_dir',type=str,default='./train/bj_airquality/GRU/no_local_impute/long dataset(5000-1000)_new/', help = 'directory of the weights.' )
    opt = parser.parse_args()
    return opt

if __name__=='__main__':
    start_time = datetime.datetime.now()
    gc.collect()
    project_dir = os.getcwd()
    os.chdir(project_dir)
    config = fl_config()
    poolSize = config.poolSize

    #data_dir = './data/activity/processed/data.pt'
    #data_dir = './data/physionet/processed/set-a_0.0.pt'
    #data_dir = './data/climate/data/processed/cleaned_df.csv'
    #data_dir = 'C:/Users/sharo/Documents/fl_imts/data/PhysioNet/ecg-id-database-1.0.0/ecg-id-database-1.0.0/Person_01/output.csv'
    #data_dir = 'C:/Users/sharo/Documents/fl_imts/data/PhysioNet/auditory-evoked-potential-eeg-biometric-dataset-1.0.0/auditory-evoked-potential-eeg-biometric-dataset-1.0.0/Filtered_Data/s01_ex01_s01.csv'
    #data_dir = './data/mimic_icu/mimic_preprocessed.csv'
    #graph_dir = './graph/5000-1000/eeg/'
    #log_dir = './log/5000-1000/eeg/'
    #output_dir = './output/5000-1000/eeg/'
    opt = get_parser()
    data_dir = opt.data_dir
    graph_dir = opt.graph_dir
    log_dir =opt.log_dir
    output_dir =opt.output_dir
    train_data_dir=data_dir+'X_train.csv'
    test_data_dir=data_dir+'X_test.csv'
    save_dir = opt.save_dir
    orig,cols_orig = airquality_dataLoad(data_dir)
    #orig,cols_orig = uci_dataLoad(train_data_dir,test_data_dir)
    #orig,cols_orig = climate_dataLoad_samples(data_dir)
    #orig,cols_orig = eeg_dataLoad(data_dir)
    #orig,cols_orig = test_dataLoad(data_dir)
    #orig,cols_orig = finance_dataLoad(data_dir)
    #orig,cols_orig = climate_dataLoad(data_dir)
    #orig,cols_orig = mimicicu_dataLoad(data_dir)
    #orig,cols_orig = physionet_dataLoad(data_dir)
    #orig,cols_orig = activity_dataLoad(data_dir)
    #orig,cols_orig = activity_dataLoad_pt(data_dir)
    #orig,cols_orig = ecg_dataLoad(data_dir)
    print(len(orig))

    
    if os.path.exists(graph_dir)==False:
        os.makedirs(graph_dir)
    if os.path.exists(log_dir)==False:
        os.makedirs(log_dir)
    if os.path.exists(output_dir)==False:
        os.makedirs(output_dir)
    if os.path.exists(save_dir)==False:
        os.makedirs(save_dir)

    #start = 0
    timeSequence = str(datetime.datetime.now())[20:26]
    na_replacement = -9999
    x,y,x_impute,x_train,y_train,x_test,y_test,y_actual,start,trainSize,testSize,predictSize,sampleSize= preprocess.dataSplit(orig,timeSequence,opt,cols_orig,na_replacement)
    #-----------------------Predict with daily refreshed data, e.g.: predict 30 or 100 days consecutively based on Day_t-1 data---------------------
    
    y_predict, y_actual = predict.FL_train_nn(x_train,y_train,x_test,y_test,y_actual,x_impute,cols_orig,timeSequence,start,trainSize,testSize,predictSize,opt)
    #-----------------------Predict in a time window: e.g.: predict 30 days or 100 days based on Day_0 data----------------------
    #y_predict, y_actual = predict.FL_train_predict_window(x_train,y_train,x_test,y_test,y_actual,cols_orig,timeSequence,start,trainSize,testSize,predictSize,opt)
    #-----------------------Using Centralized BiRNN to predict in a time window----------------------
    #y_sample = y_test.append(y_actual)

    #y_predict, y_actual = brnn_centralized.neuralNetwork.train(x_train,y_train,x_test,y_test,y_actual)
    #-----------------------Using ARIMA to predict  with daily refreshed data, e.g.: predict 30 or 100 days consecutively based on Day_t-1 data----------------------
    #y_predict, y_actual = predict.arima(x_impute,x_train,y_train,x_test,y_test,y_actual)
    y_predict_fl = utils.fl_convertion(y_predict).reshape(-1,1)
    y_actual_fl = utils.fl_convertion(y_actual).reshape(-1,1)
    print('original data is: ')
    print(y_actual)
    print('prediction is: ')
    print(y_predict)
    mse,mae = eval.evaluation.evaluation(y_actual_fl,y_predict_fl,opt)
    print(mse,mae )
    #fig = visualize(x_actual_,x_predict_)
    fig = eval.visualize.visualize(y_actual_fl,y_predict_fl,timeSequence,start,predictSize,cols_orig,opt)   
    df_result = eval.visualize.output(y_actual_fl,y_predict_fl,timeSequence,start,opt)   
    #df_result = output(y_actual_fl,y_predict_fl)
    fig = eval.visualize.visualize_bound(x)

    end_time = datetime.datetime.now()
    print("start time is {}, and end time is {}".format(str(start_time),str(end_time)))
    with open('time.log','a') as f:
        f.write(str([start_time,end_time, end_time-start_time]))
        f.close()
    data_category = data_dir.split('/')[2]
    with open(output_dir+'sample_size_'+data_category+'_'+str(poolSize)+'_'+timeSequence+'.log','a') as f:
        f.write(str([start_time,end_time, end_time-start_time]))
        f.close()