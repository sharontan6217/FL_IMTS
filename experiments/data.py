import pandas as pd
import numpy as np
import model
from model.Config_ablation_gru import fl_config
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import torch
from torch import load
from torch.utils.data import Dataset,DataLoader
import os
import utils
from utils.utils import federated_timegap
import datetime
from datetime import datetime,date
import random
import time

import gc

config = fl_config()
poolSize = config.poolSize
#device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
device = torch.device( "cpu")


def airquality_dataLoad(data_dir):
    global cols_orig
    df_orig = pd.read_csv(data_dir,header=0)    
    #df_merged = df_merged.replace('-9999',np.nan)
    #df_merged = df_merged.dropna()
    df = df_orig.drop(['stationName','longitude','latitude'],axis=1)
    df['TIMESTAMP']=df['utc_time']
    df = df.drop(('utc_time'),axis=1)
    gaps = federated_timegap(df)
    df = df.drop(('TIMESTAMP'),axis=1)
    cols_orig = df.columns
    df['TIMEGAP']=gaps
    print(df)


    print(len(df))
    '''
    unimputed = df[-randint-poolSize:-randint]
    for col in df.columns:
        for i in range(len(df)):
            try:
                if df.loc[i,col]==-9999:
                    if df.loc[i-1,col]!= -9999 and df.loc[i+1,col]!=-9999:
                        df.loc[i,col] = np.mean([0.8*df.loc[i-1,col],1.2*df.loc[i+1,col]])
                    else:
                        df.loc[i,col]  =np.mean(df.loc[i-8:i-1,col])
                else:
                    continue
            except Exception as e:
                    #print(e)
                    df.loc[i,col]  =np.mean(df.loc[i-8:i-1,col])
    '''
    orig = df[-poolSize:]
    print(orig)
    print(cols_orig)
    #y_orig = data[-poolSize:]
    #x = np.array(x).reshape(-1,1)
    #y = np.array(y).reshape(-1,1)
    #print(len(data),len(x_orig),len(y_orig))
    return orig,cols_orig
def mimicicu_dataLoad(data_dir):
    gc.collect()
    
    df_orig = pd.read_csv(data_dir,header=0)
    df_orig = df_orig.drop_duplicates().drop(('subject_id'),axis=1).sort_values(['charttime'])
    #print(df_orig)
    print(len(df_orig))
        
    '''
    #df_orig = orig[110000:130000]
    
    item_list=[]
    for col in df_merged.columns:
        if 'ITEMID_' in col:
            item = col.split('_')[1]
            print(item)
            item_list.append(item)
    
    
    print(df_orig.columns)	

    df_orig = df_orig.drop(['ROW_ID', 'HADM_ID','VALUE', 'VALUEUOM', 'FLAG'],axis=1)[:5000000]
    df_filtered = df_orig[['ITEMID','VALUENUM']]
    df_filtered = df_filtered.dropna()
    df_filtered=df_filtered.groupby(['ITEMID']).filter(lambda x: len(x)>120000).reset_index()
    df_item = df_filtered[['ITEMID']].drop_duplicates()
    item_list = df_item['ITEMID'].values
    print(len(item_list))
    for i in range(len(item_list)):
        item = item_list[i]
        if i==0:
            df_merged = df_orig[df_orig['ITEMID']==item]
        else:
            df_temp = df_orig[df_orig['ITEMID']==item]
            df_merged = df_merged.merge(df_temp,how='outer',on=['SUBJECT_ID','CHARTTIME'],suffixes=('', '_'+str(item)))

    #df_merged=df_merged.replace(np.nan,-9999)
    df_merged = df_merged.sort_values(['SUBJECT_ID','CHARTTIME'])
    df_merged.to_csv('merged.csv',chunksize=10000)  
    
    print(df_merged[:10000])
    df_merged[2000:50000].to_csv('samples.csv')

    print(item_list)
    df=pd.DataFrame()
    for item in item_list:
        print(item)
        item = str(item)
        #item = str(item)
        for col in df_merged.columns:
            if item in col :
                col_name = 'VALUENUM_'+item
                #print(col_name)
                #print(df_merged[['valuenum_50882']])
                df[item]=df_merged[col_name]
    df['charttime'] = df_merged['CHARTTIME']
    df['subject_id'] = df_merged['SUBJECT_ID']
    df.to_csv('mimic_preprocessed.csv',chunksize=10000)
    '''
    
    start = random.randint(0,len(df_orig)-poolSize-1)
    orig = df_orig[:poolSize].reset_index().drop('index',axis=1)
    print(len(orig))
    print(orig)
    print(orig.columns)
    print(orig['charttime'])
    orig['TIMESTAMP']=orig['charttime']
    for i in range(len(orig)):
        date_candidate = orig.loc[i,'charttime'] 
        orig.loc[i,'TIMESTAMP'] = datetime.strptime(date_candidate,'%Y-%m-%d %H:%M:%S')
    orig = orig.drop(('charttime'),axis=1)
    gaps = federated_timegap(orig)
    orig_ = orig.drop(('TIMESTAMP'),axis=1)
    print(orig_.columns)
    for col in orig_.columns:
        orig_[col]=orig[col].replace(np.nan,0).astype(float)
        if sum(orig_[col])==0:
            orig=orig.drop(col,axis=1)
    orig.to_csv('orig_mimic.csv')
    orig = orig.drop(('TIMESTAMP'),axis=1)
    cols_orig = orig.columns
    orig['TIMEGAP']=gaps

    print(orig)
    
    
    print(cols_orig)
    return orig,cols_orig 
def ecg_dataLoad(data_dir):
    global cols_orig
    df_orig = pd.read_csv(data_dir,header=0,na_filter=True)  
    print(df_orig.columns) 

    df_ = df_orig.replace(-9999,np.nan)
    df_ = df_.dropna()
    df_ = df_.reset_index()
    data_01 = []
    data_02 = []
    data_03 = []
    data_04 = []
    for i in range(len(df_)):
        for j in range(len(df_.columns)):
            col = df_.columns[j]
            if 'filtered' in col.lower():
                value = df_.loc[i,col]
                if '_01' in col.lower():
                    data_01.append(value)
                elif '_02' in col.lower():
                    data_02.append(value)
                elif '_03' in col.lower():
                    data_03.append(value)
                elif '_04' in col.lower():
                    data_04.append(value)
    df = pd.DataFrame()
    df['Person_01'] = data_01
    df['Person_02'] = data_02
    df['Person_03'] = data_03
    df['Person_04'] = data_04 
    print(len(df))
    cols_orig = df.columns
    df['TIMEGAP'] = [i for i in range(len(df))]
    df['TIMEGAP'] = df['TIMEGAP'].astype(float)
    orig = df[-poolSize:]
    #y_orig = data[-poolSize:]
    #x = np.array(x).reshape(-1,1)
    #y = np.array(y).reshape(-1,1)
    #print(len(data),len(x_orig),len(y_orig))
    return orig,cols_orig
def uci_dataLoad(train_data_dir,test_data_dir):
    global cols_orig
    df_train = pd.read_csv(train_data_dir,header=0,na_filter=True)  
    print(df_train.columns) 
    
    df_test = pd.read_csv(test_data_dir,header=0,na_filter=True)  
    df = pd.concat((df_train,df_test),axis=0)
    print(df.columns) 
    df = df[['tBodyAcc-mean-X','tBodyAcc-mean-Y','tBodyAcc-mean-Z','tBodyAcc-std-X','tBodyAcc-std-Y','tBodyAcc-std-Z']]
    cols_orig = df.columns
    #df['TIMEGAP']=1
    df['TIMEGAP'] = [i for i in range(len(df))]
    print(df['TIMEGAP'] )
    df['TIMEGAP'] = df['TIMEGAP'].astype(float)
    orig = df[-poolSize:]

    #y_orig = data[-poolSize:]
    #x = np.array(x).reshape(-1,1)
    #y = np.array(y).reshape(-1,1)
    #print(len(data),len(x_orig),len(y_orig))
    return orig,cols_orig
def eeg_dataLoad(data_dir):
    global cols_orig
    df_orig = pd.read_csv(data_dir,header=0,na_filter=True)  
    print(df_orig.columns) 
    df = df_orig[['P4','Cz','F8','T7']]
    cols_orig = df.columns
    #df['TIMEGAP']=1
    df['TIMEGAP'] = [i for i in range(len(df))]
    df['TIMEGAP'] = df['TIMEGAP'].astype(float)
    '''
    data = []
    for i in range(len(df)):
        for j in range(len(df.columns)):
            col = df.columns[j]
            if 'f8' in col.lower():
                value = df.loc[i,col]
                data.append(value)
    '''

    orig = df[-poolSize:]
    #y_orig = data[-poolSize:]
    #x = np.array(x).reshape(-1,1)
    #y = np.array(y).reshape(-1,1)
    #print(len(data),len(x_orig),len(y_orig))
    return orig,cols_orig
def physionet_dataLoad(data_dir):
    global cols_orig

    orig=[]
    if  device == torch.device("cpu"):
        for r,d,f in os.walk(data_dir):
            for f_ in f:
                file_dir = r+'/'+f_
                orig_ = torch.load(file_dir,map_location=torch.device('cpu'))
                print(len(orig_))
                for i in range(len(orig_)):
                    orig.append(orig_[i])
    else:        
        for r,d,f in os.walk(data_dir):
            for f_ in f:
                file_dir = r+'/'+f_
                orig_ = torch.load(file_dir)
                for i in range(len(orig_)):
                    
                    orig.append(orig_[i])
    df_orig =  pd.DataFrame(orig,columns=['file_id','a1','b2','c3'])
    print(df_orig['b2'])


    #df_orig = pd.read_csv(data_dir,header=0,na_filter=True)  
    #print(df_orig)
    #df_orig.to_csv('physionet_orig.csv')

    b2=[]
    df_value=pd.DataFrame()
    for i in range(len(df_orig)):
        #print(b2)
        #file_id = df_orig['file_id'][i]      
        b2_array= df_orig.loc[i,'b2'].numpy()       
        #c3_array = df_orig.loc[i,'c3'].numpy()
        
        for j in range(len(b2_array)):
            #print(b2_item)
            b2_item=b2_array[j]
            #print(b2_item)
            count = 0
            for item in b2_item:
                if item>0:
                    count+=1
            #print(count)
            if count>10:
                b2.append(b2_item)
        i+=1
        '''
        for c3_item in c3_array:
            #print(c3_item)
            c3.append(c3_item)
        '''
    
      
    df_value = pd.DataFrame(b2)
    df_value.to_csv('physionet_value.csv',chunksize=1000)
    for col in df_value.columns:
        if sum(df_value[col])==0:
            df_value=df_value.drop(col,axis=1)


    #df['c3']=c3
    print(df_value)
    df_value = df_value.replace(0,np.nan)
    #print(df_value.columns)
    df=df_value[[6,7,8,9,10,12,16,17,18,20,22,25,32,40]]
    for col in df.columns:
        col_name = 'physionet_'+str(col)
        df[col_name]=df[col]
        df=df.drop(col,axis=1)
    
    cols_orig = df.columns
    orig = df[-poolSize:]

    return orig,cols_orig
def activity_dataLoad(data_dir):
    df_orig = pd.read_csv(data_dir,names=['sensor','code','number','time_stamp','data_1','data_2','data_3','activity_category'])
    
    df= df_orig[df_orig['activity_category']=='lying'].sort_values(['time_stamp'])[['time_stamp','data_1','data_2','data_3']]
    df = df.reset_index()
    print(df)
    df['TIMESTAMP']=df['time_stamp']
    for i in range(len(df)):
        date_candidate = df.loc[i,'time_stamp'] 
        df.loc[i,'TIMESTAMP'] = datetime.strptime(date_candidate,'%d.%m.%Y %H:%M:%S:%f')
    df = df.drop(('time_stamp'),axis=1)
    gaps = federated_timegap(df)

    df = df[['data_1','data_2','data_3']]
    cols_orig = df.columns
    df['TIMEGAP']=gaps
    #df.to_csv('activity_orig.csv')
    orig = df[-poolSize:]
    print(orig)
    return orig,cols_orig
    
def activity_dataLoad_pt(data_dir):
    global cols_orig
    if  device == torch.device("cpu"):
        orig = torch.load(data_dir,map_location=torch.device('cpu')) 
    else:
        orig = torch.load(data_dir)  
    print(orig)
    df_orig =  pd.DataFrame(orig,columns=['file_id','a1','b2','c3'])
    #df_orig = pd.read_csv(data_dir,header=0,na_filter=True)  
    #print(df_orig)
    df_orig.to_csv('activity_orig.csv')

    

    b2=[]
    df_value=pd.DataFrame()
    for i in range(len(df_orig)):
        #print(b2)

        #file_id = df_orig.loc[i,'file_id']
        #a1_array = df_orig.loc[i,'a1'].numpy()
        b2_array = df_orig.loc[i,'b2'].numpy()
        #c3_array = df_orig.loc[i,'c3'].numpy()
        
        for j in range(len(b2_array)):
            #print(b2_item)
            b2_item=b2_array[j]
            count = 0
            for item in b2_item:
                if abs(item)>0:
                    count+=1
            #print(count)
            if count>1:
                b2.append(b2_item)
        '''
        for a1_item in a1_array:
            #print(c3_item)
            a1.append(a1_item)

        for c3_item in c3_array:
            #print(c3_item)
            c3.append(c3_item)
        '''
        i+=1

    data_category = data_dir.split('/')[2]
    data = './data/'+data_category

    df_value = pd.DataFrame(b2)
    df_value.to_csv(data+'/activity_value.csv')
    for col in df_value.columns:
        df_value[col]=df_value[col].astype(float)
        if sum(df_value[col])==0:
            df_value=df_value.drop(col,axis=1)
    #df['c3']=c3
    #print(df_value)

    #print(df_value.columns)
    df=df_value[[0,1,2,3,4,5]]

    
    for col in df.columns:
        col_name = 'activity_'+str(col)
        df[col_name]=df[col]
        df=df.drop(col,axis=1)
    df['sum']=df[df.columns].sum(axis=1)
    df = df[df['sum']!=0]
    df = df.drop('sum',axis=1)
    df = df.replace(0,np.nan)

    cols_orig = df.columns
    orig = df[-poolSize:]

    

    return orig,cols_orig
def climate_dataLoad(data_dir):
    global cols_orig
    df_orig = pd.read_csv(data_dir,header=0)    
    #df_merged = df_merged.replace('-9999',np.nan)
    #df_merged = df_merged.dropna()
    df = df_orig.drop(['COOP_ID','TIME_STAMP'],axis=1)

    '''
    unimputed = df[-randint-poolSize:-randint]
    for col in df.columns:
        for i in range(len(df)):
            try:
                if df.loc[i,col]==-9999:
                    if df.loc[i-1,col]!= -9999 and df.loc[i+1,col]!=-9999:
                        df.loc[i,col] = np.mean([0.8*df.loc[i-1,col],1.2*df.loc[i+1,col]])
                    else:
                        df.loc[i,col]  =np.mean(df.loc[i-8:i-1,col])
                else:
                    continue
            except Exception as e:
                    #print(e)
                    df.loc[i,col]  =np.mean(df.loc[i-8:i-1,col])
    '''
    orig = df[-poolSize:]
    
    print(orig)
    cols_orig = df.columns
    print(cols_orig)
    #y_orig = data[-poolSize:]
    #x = np.array(x).reshape(-1,1)
    #y = np.array(y).reshape(-1,1)
    #print(len(data),len(x_orig),len(y_orig))
    return orig,cols_orig
def climate_dataLoad_samples(data_dir):
    global cols_orig
    df_orig = pd.read_csv(data_dir,header=0)
    df_orig.to_csv('orig.csv')
    elements = set(df_orig['ELEMENT'])
    print(elements)
    #print(df_orig)
    df_orig = df_orig[['COOP_ID','YEAR','MONTH','DAY','ELEMENT','VALUE','DATE']]
    print(df_orig)
    df_merged = pd.DataFrame()  
    for element in elements:
        print(element)
        df_merged_ = df_orig[df_orig['ELEMENT']==element]
        if len(df_merged)==0:
            df_merged = df_merged_
            print(df_merged)
            df_merged['VALUE_'+element]=df_merged['VALUE']
        else:
            print(df_merged_)
            df_merged = df_merged.merge(df_merged_,how='outer',on=['COOP_ID','YEAR','MONTH','DAY'],suffixes=('', '_'+element))
            print(df_merged)
        df_merged[element]=df_merged['VALUE_'+element]
        df_merged = df_merged.replace('-9999',np.nan)
        #df_merged = df_merged.dropna()

    print(df_merged)
    sample_coop_id = list(set(df_merged['COOP_ID']))[0]
    df_merged.to_csv('merged.csv')
    df_sample = df_merged[df_merged['COOP_ID']==sample_coop_id]
    df = pd.DataFrame()
    for element in elements:
        df['COOP_ID'] = df_sample['COOP_ID']
        df['YEAR'] = df_sample['YEAR'].astype(int)
        df['MONTH'] = df_sample['MONTH'].astype(int)
        df['DAY'] = df_sample['DAY'].astype(int)
        df['DATE'] = pd.to_datetime({'year':df['YEAR'],'month':df['MONTH'],'day':df['DAY']})
        df[element] = df_sample['VALUE_'+element].astype(float)
    df = df.sort_values(['COOP_ID','YEAR','MONTH','DAY']).reset_index()
    df.to_csv('clean.csv')
    print(df)
    orig = df[-poolSize:]
    gaps = federated_timegap(orig)


    orig = orig.drop(['index','COOP_ID','YEAR','MONTH','DAY','DATE'],axis=1)
    cols_orig = orig.columns






    orig['TIMEGAP']=gaps
    #orig=df
    print(orig)

    print(cols_orig)
    #y_orig = data[-poolSize:]
    #x = np.array(x).reshape(-1,1)
    #y = np.array(y).reshape(-1,1)
    #print(len(data),len(x_orig),len(y_orig))
    return orig,cols_orig
def test_dataLoad(data_dir):
    global cols_orig
    df_orig = pd.read_csv(data_dir,header=0,na_filter=True)  
    print(df_orig.columns) 
    df = df_orig[['ACLIgG','ACLIgM','25-VITD3','25-VITD','LA']]
    cols_orig = df.columns

    '''
    data = []
    for i in range(len(df)):
        for j in range(len(df.columns)):
            col = df.columns[j]
            if 'f8' in col.lower():
                value = df.loc[i,col]
                data.append(value)
    '''

    orig = df[-poolSize:]
    #y_orig = data[-poolSize:]
    #x = np.array(x).reshape(-1,1)
    #y = np.array(y).reshape(-1,1)
    #print(len(data),len(x_orig),len(y_orig))
    return orig,cols_orig
def finance_dataLoad(data_dir):
    global cols_orig
    df_orig = pd.read_csv(data_dir,header=0,na_filter=True)  
    print(df_orig.columns) 
    df = df_orig[['823 | Share Price (Daily)(HK$)','Gold Price','Treasury 5 years Yield']]
    cols_orig = df.columns

    '''
    data = []
    for i in range(len(df)):
        for j in range(len(df.columns)):
            col = df.columns[j]
            if 'f8' in col.lower():
                value = df.loc[i,col]
                data.append(value)
    '''

    orig = df[-poolSize:]
    #y_orig = data[-poolSize:]
    #x = np.array(x).reshape(-1,1)
    #y = np.array(y).reshape(-1,1)
    #print(len(data),len(x_orig),len(y_orig))
    return orig,cols_orig