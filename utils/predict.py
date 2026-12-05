import pandas as pd
import numpy as np
from numpy import log10, log2, exp2
import os
import sklearn
from sklearn import tree
from sklearn import metrics
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import auc,f1_score,accuracy_score,mean_absolute_error,mean_squared_error
from sklearn.metrics import confusion_matrix, accuracy_score, roc_auc_score,roc_curve, precision_recall_curve,auc, f1_score,silhouette_score,normalized_mutual_info_score, adjusted_rand_score
from sklearn.model_selection import train_test_split 
import scipy
from scipy import special
import tensorflow_privacy
from tensorflow_privacy.privacy.analysis import compute_dp_sgd_privacy_lib
from tensorflow_privacy.privacy.privacy_tests.membership_inference_attack import membership_inference_attack as mia
from tensorflow_privacy.privacy.privacy_tests.membership_inference_attack.data_structures import AttackInputData, AttackType
import utils
from utils.utils import fl_convertion,orig_recovery,reverse_normalization,reverse_standardation
import model
from model import brnn,tsa
from model.brnn import neuralNetwork
import tensorflow as tf
import math
import argparse
import datetime
import random
import time
import matplotlib.pyplot as plt
from model.Config_ablation_gru import brnn_config,fl_config
from model import federated_learning_nn
import gc



scaler = MinMaxScaler()
#scaler = StandardScaler()





def FL_train_nn(x_train,y_train,x_test,y_test,y_actual,x_impute,cols_orig,timeSequence,start,trainSize,testSize,predictSize,opt):
    gc.collect()
    len_cols = len(cols_orig)

    y_train_orig=y_train
    #x_train_orig = x_train
    print('-----------------------------------------y_origin is--------------------------------------')
    print(y_train_orig)
    print('-----------------------------------------y_actual is--------------------------------------')
    print(y_actual)
    
    #y_actual=scaler_y.transform(y_actual)
    x_total = np.concatenate([x_train,x_test],axis=0)
    scaler_x = scaler.fit(x_total)
    x_train=scaler_x.transform(x_train)
    x_test=scaler_x.transform(x_test)
    #x_impute = scaler_x.transform(x_impute)
    #y_actual=scaler.transform(y_actual)
    y_total = np.concatenate([y_train,y_test],axis=0)
    scaler_y=scaler.fit(y_total)
    y_train = scaler_y.transform(y_train)
    y_test=scaler_y.transform(y_test)
    y_actual = scaler_y.transform(y_actual)
    #x_impute = scaler.transform(x_impute)
    #x_actual = x_impute[trainSize:trainSize+testSize]
    #x_actual = scaler.transform(x_actual)
    #x_train=np.reshape(x_train,(x_train.shape[0],x_train.shape[1],1))
    #x_test=np.reshape(x_test,(x_test.shape[0],x_test.shape[1],1))
    
    with open ('train_predict.log','w') as f:
        f.write('-----------------x_train is-------------\n')
        f.write(str(x_train))
        f.write('-----------------y_train is-------------\n')
        f.write(str(y_train))
        f.write('-----------------x_test is-------------\n')
        f.write(str(x_test))
        f.write('-----------------y_test is-------------\n')
        f.write(str(y_test))
        f.write('-----------------y_actual is-------------\n')
        f.write(str(y_actual))
        f.close()
    graph_dir = opt.graph_dir
    brnn_graph_dir=graph_dir+'accuracy/predict/'
    predict_model_dir = opt.save_dir+'train.keras'
    if os.path.exists(brnn_graph_dir)==False:
        os.makedirs(brnn_graph_dir)
    if os.path.exists(predict_model_dir)==True:
        model_predict = tf.keras.models.load_model(predict_model_dir)
    else:
        client_datasets,test_datasets=federated_learning_nn.dataProcess_predict(x_train,y_train,x_test,y_test)
        state,model_weights,metrics,loss,mae= federated_learning_nn.train(client_datasets)
        model_predict,test_metrics=federated_learning_nn.eval(test_datasets,state,model_weights)
        model_predict.save(opt.save_dir+'train.keras')
        fig = federated_learning_nn.fl_visualize(loss,mae,timeSequence,start,brnn_graph_dir)
    x_test_fl = fl_convertion(x_test)

    
    #meta_optimizer = optim.Adam(param_dict, lr=0.001)
    # Dummy tasks for demonstration
    for j in range(predictSize):
        print(j)
        gc.collect()
        if j==0:
            #y_predict,model_predict = selfTrainingClassifier.selfTrainingClassifier(model_predict,x_train,y_train,x_test,y_test)
            y_predict_fl = model_predict.predict(x_test_fl)
            y_predict_fl = y_predict_fl.astype(np.float32)
            #print('---------------------predicted y is-------------------')
            #print(y_predict_fl)
        else:
            #client_datasets,test_datasets=federated_learning_nn.dataProcess(x_train,y_train,x_actual,y_predict_fl)
            #state,metrics = federated_learning_nn.train(client_datasets)
            #model_predict=federated_learning_nn.eval(test_datasets,state,metrics)
            #y_predict,model_predict = selfTrainingClassifier.selfTrainingClassifier(model_predict,x_train,y_train,x_actual,y_predict)
            x_actual_fl = fl_convertion(x_actual)
            y_predict_fl = model_predict.predict(x_actual_fl)
            #print('---------------------predicted y is-------------------')
            #print(y_predict_fl)
            y_predict_fl = y_predict_fl.astype(np.float32)

        df_predict = pd.DataFrame()

        for n in range(len(cols_orig)):
            #print(cols_orig[n])
            col_name = cols_orig[n]
            if n==0:
                df_predict[col_name]=np.array(y_predict_fl).reshape(-1,)[:testSize]
            else:
                df_predict[col_name]=np.array(y_predict_fl).reshape(-1,)[testSize*n:testSize*(n+1)]

        print(df_predict)
        x_new=df_predict.values[-1:].reshape(1,-1)
        #x_new=df_predict.values[min(0,-j-1):]
        #x_new = np.reshape(np.array(x_new),((j+1),len_cols))
        print(x_new)

        x_actual1 = x_impute[trainSize+j+1:trainSize+testSize+j]
        print(x_actual1)
        #print(x_actual1.shape)

        x_actual1=scaler_x.transform(x_actual1)
        x_actual = np.append(x_actual1,x_new,axis=0).astype(np.float32)
        #x_actual = scaler.transform(x_actual)
        #x_actual=fl_convertion(x_actual)
        print(x_actual)
        #x_new=x_predict[-1].reshape(-1,1)
        #x_actual1 = x[-start+j:-start+trainSize+testSize+j-1]
        #x_actual = np.append(x_actual1,x_new,axis=0).reshape(-1,1)
        #y_predict.append(x_new)
        j=j+1
    print(len(y_predict_fl))
    df_predict = pd.DataFrame()

    for n in range(len(cols_orig)):
        print(cols_orig[n])
        col_name = cols_orig[n]
        if n==0:
            df_predict[col_name]=np.array(y_predict_fl).reshape(-1,)[:testSize]
        else:
            df_predict[col_name]=np.array(y_predict_fl).reshape(-1,)[testSize*n:testSize*(n+1)]


    print(len(df_predict))
    print(df_predict)
    
    y_predict_ = df_predict.values
    #y_predict_ = reverse_normalization(y_train_orig,y_predict_,cols_orig)
    #y_predict_ = reverse_standardation(x_total,y_predict_,cols_orig)
    y_predict = y_predict_[-predictSize:]
    
    print(len(y_predict))
    #y_predict = np.array(y_predict).reshape(-1,1)
    print('original data is: ')
    print(y_actual)
    print('prediction is: ')
    print(y_predict)
    del x_new
    #scale_y= scaler.fit(y_impute)
    #y_actual = scaler_y.transform(y_actual)
    #y_predict = scaler_y.transform(y_predict)
    #y_actual = scaler.fit_transform(y_actual)
    #y_predict = scaler.fit_transform(y_predict)    
    print('start is: ',start)
    config = fl_config()
    attack_summary = privacyReport(x_train,x_test,y_train,y_test, model_predict,timeSequence,start,opt)
    eps, optimal_order = compute_dp_sgd_privacy_lib(
        n=len(y_train),
        batch_size = config.batch_size,
        noise_multiplier=0.5,
        epochs=200,
        delta=1/(2*len(y_train))
    )
    print(eps,optimal_order)
    return y_predict, y_actual


def FL_train_predict_window(x_train,y_train,x_test,y_test,y_actual,cols_orig,timeSequence,start,trainSize,testSize,predictSize,opt):
    

    gc.collect()
    len_cols = len(cols_orig)

    y_train_orig=y_train
    #x_train_orig = x_train
    print('-----------------------------------------y_origin is--------------------------------------')
    print(y_train_orig)
    print('-----------------------------------------y_actual is--------------------------------------')
    print(y_actual)
    
    #y_actual=scaler_y.transform(y_actual)
    x_total = np.concatenate([x_train,x_test],axis=0)
    scaler_x = scaler.fit(x_total)
    x_train=scaler_x.transform(x_train)
    x_test=scaler_x.transform(x_test)
    x_total_impute = scaler_x.transform(x_total)
    #x_impute = scaler_x.transform(x_impute)
    #y_actual=scaler.transform(y_actual)
    y_total = np.concatenate([y_train,y_test],axis=0)
    scaler_y=scaler.fit(y_total)
    y_train = scaler_y.transform(y_train)
    y_test=scaler_y.transform(y_test)
    y_actual = scaler_y.transform(y_actual)
    #x_impute = scaler.transform(x_impute)
    #x_actual = x_impute[trainSize:trainSize+testSize]
    #x_actual = scaler.transform(x_actual)
    #x_train=np.reshape(x_train,(x_train.shape[0],x_train.shape[1],1))
    #x_test=np.reshape(x_test,(x_test.shape[0],x_test.shape[1],1))
    
    with open ('train_predict.log','w') as f:
        f.write('-----------------x_train is-------------\n')
        f.write(str(x_train))
        f.write('-----------------y_train is-------------\n')
        f.write(str(y_train))
        f.write('-----------------x_test is-------------\n')
        f.write(str(x_test))
        f.write('-----------------y_test is-------------\n')
        f.write(str(y_test))
        f.close()
    graph_dir = opt.graph_dir
    brnn_graph_dir=graph_dir+'accuracy/'
    if os.path.exists(brnn_graph_dir)==False:
        os.makedirs(brnn_graph_dir)
    client_datasets,test_datasets=federated_learning_nn.dataProcess_predict(x_train,y_train,x_test,y_test)
    state,metrics,loss,mae= federated_learning_nn.train(client_datasets)
    model_predict,test_metrics=federated_learning_nn.eval(test_datasets,state)
    model_predict.save(opt.save_dir+'train.keras')
    fig = federated_learning_nn.fl_visualize(loss,mae,timeSequence,start,brnn_graph_dir)
    x_test_fl = fl_convertion(x_test)
    x_actual1 = x_total_impute[trainSize:trainSize+testSize]
    
    #meta_optimizer = optim.Adam(param_dict, lr=0.001)
    # Dummy tasks for demonstration
    for j in range(predictSize):
        print(j)
        gc.collect()
        if j==0:
            #y_predict,model_predict = selfTrainingClassifier.selfTrainingClassifier(model_predict,x_train,y_train,x_test,y_test)
            y_predict_fl = model_predict.predict(x_test_fl)
            y_predict_fl = y_predict_fl.astype(np.float32)
            print('---------------------predicted y is-------------------')
            print(y_predict_fl)
        else:
            #client_datasets,test_datasets=federated_learning_nn.dataProcess(x_train,y_train,x_actual,y_predict_fl)
            #state,metrics = federated_learning_nn.train(client_datasets)
            #model_predict=federated_learning_nn.eval(test_datasets,state,metrics)
            #y_predict,model_predict = selfTrainingClassifier.selfTrainingClassifier(model_predict,x_train,y_train,x_actual,y_predict)
            x_actual_fl = fl_convertion(x_actual)
            y_predict_fl = model_predict.predict(x_actual_fl)
            print('---------------------predicted y is-------------------')
            print(y_predict_fl)
            y_predict_fl = y_predict_fl.astype(np.float32)

        df_predict = pd.DataFrame()

        for n in range(len(cols_orig)):
            #print(cols_orig[n])
            col_name = cols_orig[n]
            if n==0:
                df_predict[col_name]=np.array(y_predict_fl).reshape(-1,)[:testSize]
            else:
                df_predict[col_name]=np.array(y_predict_fl).reshape(-1,)[testSize*n:testSize*(n+1)]

        print(df_predict)
        x_new=df_predict.values[-1:].reshape(1,-1)
        #x_new=df_predict.values[min(0,-j-1):]
        #x_new = np.reshape(np.array(x_new),((j+1),len_cols))
        print(x_new)


        x_actual = np.append(x_actual1,x_new,axis=0).astype(np.float32)
        #x_actual = scaler.transform(x_actual)
        #x_actual=fl_convertion(x_actual)
        print(x_actual)
        #x_new=x_predict[-1].reshape(-1,1)
        #x_actual1 = x[-start+j:-start+trainSize+testSize+j-1]
        #x_actual = np.append(x_actual1,x_new,axis=0).reshape(-1,1)
        #y_predict.append(x_new)
        j=j+1
    print(len(y_predict_fl))
    df_predict = pd.DataFrame()

    for n in range(len(cols_orig)):
        print(cols_orig[n])
        col_name = cols_orig[n]
        if n==0:
            df_predict[col_name]=np.array(y_predict_fl).reshape(-1,)[:testSize]
        else:
            df_predict[col_name]=np.array(y_predict_fl).reshape(-1,)[testSize*n:testSize*(n+1)]


    print(len(df_predict))
    print(df_predict)
    
    y_predict_ = df_predict.values
    #y_predict_ = reverse_normalization(y_train_orig,y_predict_,cols_orig)
    #y_predict_ = reverse_standardation(x_total,y_predict_,cols_orig)
    y_predict = y_predict_[-predictSize:]
    
    print(len(y_predict))
    #y_predict = np.array(y_predict).reshape(-1,1)
    print('original data is: ')
    print(y_actual)
    print('prediction is: ')
    print(y_predict)
    del x_new
    #scale_y= scaler.fit(y_impute)
    #y_actual = scaler_y.transform(y_actual)
    #y_predict = scaler_y.transform(y_predict)
    
    print('start is: ',start)

    return y_predict, y_actual

def privacyReport(x_train,x_test,y_train,y_test, predict_model,timeSequence,start,opt):
    x_train_fl = fl_convertion(x_train)
    x_test_fl = fl_convertion(x_test)
    logits_train = predict_model.predict(x_train_fl)
    logits_test = predict_model.predict(x_test_fl)
    probs_train = special.softmax(x_train,axis=1)
    probs_test = special.softmax(x_test,axis=1)
    loss_train=[]
    loss_test=[]
    for i in range(len(y_train)):
        loss = mean_squared_error(y_train[i],logits_train[i])
        loss_train.append(loss)
    for i in range(len(y_test)):
        loss = mean_squared_error(y_test[i],logits_test[i])
        loss_test.append(loss)
    loss_train=np.array(loss_train).reshape(-1,)
    loss_test=np.array(loss_test).reshape(-1,)

    attack_input = AttackInputData(
        logits_train=logits_train,
        logits_test=logits_test,
    )
    attack_result = mia.run_attacks(
        AttackInputData(
        logits_train=logits_train,
        logits_test=logits_test,
        ),
        attack_types=(
            AttackType.THRESHOLD_ATTACK,
            AttackType.LOGISTIC_REGRESSION
        ),
    )
    attack_summary = attack_result.summary(by_slices=True)
    print(attack_summary)
    log_dir = opt.log_dir
    log_name = timeSequence+'_'+str(start)+'_'+'attack_summary.log'
    with open (log_dir+log_name,'a') as f:
        f.write(str(attack_summary))
        f.close()
    return attack_summary

def arima(x_impute,x_train,y_train,x_test,y_test,y_actual):
    print(x_train.shape)
    NUM_CLIENTS = x_train.shape[1]
    x_total = np.concatenate((x_train,x_test),axis=0)
    scaler_x = scaler.fit(x_total)
    x_train=scaler_x.transform(x_train)
    x_test=scaler_x.transform(x_test)
    x_total = scaler_x.transform(x_total)


    #x_impute = scaler_x.transform(x_impute)
    #y_actual=scaler.transform(y_actual)
    y_total = np.concatenate([y_train,y_test],axis=0)
    scaler_y=scaler.fit(y_total)
    y_train = scaler_y.transform(y_train)
    y_test=scaler_y.transform(y_test)
    y_actual = scaler_y.transform(y_actual)
    print(len(x_train),len(y_train),len(x_test),len(y_test),len(y_actual),len(x_impute))

    trainSize = len(y_train)*NUM_CLIENTS
    testSize = len(y_test)*NUM_CLIENTS
    predictSize = len(y_actual)*NUM_CLIENTS
    #x_actual1 = x_impute[trainSize:trainSize+testSize]
    
    x_test = fl_convertion(x_test).reshape(-1,1)
    x_impute = fl_convertion(x_impute).reshape(-1,1)
    y_predict=[]
    for j in range(predictSize):
        if j==0:
            x_predict, model_name = tsa.arima(x_test)
            #x_predict, model_name = tsa.ar(x_test)
            #x_predict, model_name = tsa.uecm(x_train,y_train,x_test)
            #x_predict, model_name = tsa.ardl(x_test)
        else:
            x_predict, model_name = tsa.arima(x_actual) 
            #x_predict, model_name = tsa.ar(x_actual) 
            #x_predict, model_name = tsa.uecm(x_train,y_train,x_actual) 
            #x_predict, model_name = tsa.ardl(x_actual) 
        x_new=x_predict.reshape(-1,1)
        x_actual1 = x_impute[trainSize+j:trainSize+testSize+j]
        x_actual1 = scaler.fit_transform(x_actual1)
        x_actual = np.append(x_actual1,x_new,axis=0)
        y_predict.append(x_new)
        j=j+1
    y_predict = np.array(y_predict).reshape(-1,1)
    print('original data is: ')
    print(y_actual)
    print('prediction is: ')
    print(y_predict)
    del x_new
    return y_predict, y_actual