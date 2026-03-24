import os

import numpy as np
from uncertainty_func.utils import *


def get_data_recording_filenname(outdir,evaluation_type, file_target,typeName,begindate,enddate, nchannel,description, **args):
    width = args.get('width', 11)
    height = args.get('height', 11)
    depth = args.get('depth', 3)
    entity = args.get('entity', 'ACAG-NorthAmericaDailyPM25')
    project = args.get('project', 'Daily_PM25_DL_2024')
    sweep_id = args.get('sweep_id', None)
    d_model = args.get('d_model', 64)
    n_head = args.get('n_head', 8)
    ffn_hidden = args.get('ffn_hidden', 256)
    num_layers = args.get('num_layers', 6)
    max_len = args.get('max_len', 1000)
    CNN_nchannel = args.get('CNN_nchannel', 4)
    Transformer_nchannel = args.get('Transformer_nchannel', 3)
    if Apply_CNN_architecture:
        Model_structure_type = 'CNNModel'    
        file_name = '{}_{}_{}_{}_{}_{}x{}_{}-{}_{}Channel{}'.format(Model_structure_type, evaluation_type,file_target,typeName, species, width, height, begindate,enddate,nchannel,description)
        
    elif Apply_3D_CNN_architecture:
        if MoE_Settings:
            Model_structure_type = '3DCNN_MoE_{}Experts_Model'.format(MoE_num_experts)
        elif MoCE_Settings:
            Model_structure_type = '3DCNN_MoCE_{}Experts_Model'.format(MoCE_num_experts)
        else:
            Model_structure_type = 'CNN3DModel'     
        file_name = '{}_{}_{}_{}_{}_{}x{}x{}_{}-{}_{}Channel{}'.format(Model_structure_type, evaluation_type,file_target,typeName, species, depth,width, height, begindate,enddate,nchannel,description)
        
    elif Apply_Transformer_architecture:
        Model_structure_type = 'TransformerModel'            
        file_name = '{}_{}_{}_{}_{}_{}dmodel_{}heads_{}ffnHidden_{}numlayers_{}lens_{}-{}_{}Channel{}'.format(Model_structure_type, evaluation_type, file_target,typeName, species, d_model, n_head, ffn_hidden, num_layers, max_len, begindate,enddate,nchannel,description)
        
    elif Apply_CNN_Transformer_architecture:
        Model_structure_type = 'CNNTransformerModel'   
        file_name = '{}_{}_{}_{}_{}_{}x{}_{}dmodel_{}heads_{}ffnHidden_{}numlayers_{}lens_{}-{}_{}CNNChannel_{}TransformerChannel{}'.format(Model_structure_type, evaluation_type, file_target,typeName, species, width,height, d_model, n_head, ffn_hidden, num_layers, max_len, begindate,enddate,CNN_nchannel,Transformer_nchannel,description)
    if len(file_name) > 251:
        ## cut the filename to make the file name shorter if it exceeds the limit
        file_name = file_name[:251]
    file_name = file_name + '.npy'
    outfile = outdir + file_name
    return outfile


def load_BLISCO_recording(species, version, begindates,enddates, evaluation_type, typeName, nchannel,special_name,**args):
    width = args.get('width', 11)
    height = args.get('height', 11)
    depth = args.get('depth', 3)
    entity = args.get('entity', 'ACAG-NorthAmericaDailyPM25')
    project = args.get('project', 'Daily_PM25_DL_2024')
    sweep_id = args.get('sweep_id', None)
    d_model = args.get('d_model', 64)
    n_head = args.get('n_head', 8)
    ffn_hidden = args.get('ffn_hidden', 256)
    num_layers = args.get('num_layers', 6)
    max_len = args.get('max_len', 1000)
    CNN_nchannel = args.get('CNN_nchannel', 4)
    Transformer_nchannel = args.get('Transformer_nchannel', 3)
    indir = '/s.siyuan/my-projects2/Projects/Daily_PM25_DL_2024/code/Training_Validation_Estimation/' + '{}/{}/Results/results-DataRecording/{}/'.format(species, version,evaluation_type)
    if not os.path.isdir(indir):
        raise ValueError('The {} directory does not exist!'.format(indir))
    obs_data_infile = get_data_recording_filenname(outdir=indir,evaluation_type=evaluation_type,file_target='ObsDataRecording',typeName=typeName,nchannel=nchannel,description=special_name,width=width,height=height,depth=depth,d_model=d_model,n_head=n_head,ffn_hidden=ffn_hidden,num_layers=num_layers,max_len=max_len,begindate=begindates,enddate=enddates,entity=entity,project=project,sweep_id=sweep_id,CNN_nchannel=CNN_nchannel,Transformer_nchannel=Transformer_nchannel)
    final_data_infile = get_data_recording_filenname(outdir=indir,evaluation_type=evaluation_type,file_target='FinalDataRecording',typeName=typeName,nchannel=nchannel,description=special_name,width=width,height=height,depth=depth,d_model=d_model,n_head=n_head,ffn_hidden=ffn_hidden,num_layers=num_layers,max_len=max_len,begindate=begindates,enddate=enddates,entity=entity,project=project,sweep_id=sweep_id,CNN_nchannel=CNN_nchannel,Transformer_nchannel=Transformer_nchannel)
    #geo_data_infile = get_data_recording_filenname(outdir=indir,evaluation_type=evaluation_type,file_target='GeoDataRecording',typeName=typeName,nchannel=nchannel,description=special_name,width=width,height=height,depth=depth,d_model=d_model,n_head=n_head,ffn_hidden=ffn_hidden,num_layers=num_layers,max_len=max_len,begindate=begindates,enddate=enddates,entity=entity,project=project,sweep_id=sweep_id,CNN_nchannel=CNN_nchannel,Transformer_nchannel=Transformer_nchannel)
    sites_infile = get_data_recording_filenname(outdir=indir,evaluation_type=evaluation_type,file_target='SitesRecording',typeName=typeName,nchannel=nchannel,description=special_name,width=width,height=height,depth=depth,d_model=d_model,n_head=n_head,ffn_hidden=ffn_hidden,num_layers=num_layers,max_len=max_len,begindate=begindates,enddate=enddates,entity=entity,project=project,sweep_id=sweep_id,CNN_nchannel=CNN_nchannel,Transformer_nchannel=Transformer_nchannel)
    dates_infile = get_data_recording_filenname(outdir=indir,evaluation_type=evaluation_type,file_target='DatesRecording',typeName=typeName,nchannel=nchannel,description=special_name,width=width,height=height,depth=depth,d_model=d_model,n_head=n_head,ffn_hidden=ffn_hidden,num_layers=num_layers,max_len=max_len,begindate=begindates,enddate=enddates,entity=entity,project=project,sweep_id=sweep_id,CNN_nchannel=CNN_nchannel,Transformer_nchannel=Transformer_nchannel)
    #training_obs_data_infile = get_data_recording_filenname(outdir=indir,evaluation_type=evaluation_type,file_target='TrainingObsDataRecording',typeName=typeName,nchannel=nchannel,description=special_name,width=width,height=height,depth=depth,d_model=d_model,n_head=n_head,ffn_hidden=ffn_hidden,num_layers=num_layers,max_len=max_len,begindate=begindates,enddate=enddates,entity=entity,project=project,sweep_id=sweep_id,CNN_nchannel=CNN_nchannel,Transformer_nchannel=Transformer_nchannel)
    #training_final_data_infile = get_data_recording_filenname(outdir=indir,evaluation_type=evaluation_type,file_target='TrainingFinalDataRecording',typeName=typeName,nchannel=nchannel,description=special_name,width=width,height=height,depth=depth,d_model=d_model,n_head=n_head,ffn_hidden=ffn_hidden,num_layers=num_layers,max_len=max_len,begindate=begindates,enddate=enddates,entity=entity,project=project,sweep_id=sweep_id,CNN_nchannel=CNN_nchannel,Transformer_nchannel=Transformer_nchannel)
    training_sites_infile = get_data_recording_filenname(outdir=indir,evaluation_type=evaluation_type,file_target='TrainingSitesRecording',typeName=typeName,nchannel=nchannel,description=special_name,width=width,height=height,depth=depth,d_model=d_model,n_head=n_head,ffn_hidden=ffn_hidden,num_layers=num_layers,max_len=max_len,begindate=begindates,enddate=enddates,entity=entity,project=project,sweep_id=sweep_id,CNN_nchannel=CNN_nchannel,Transformer_nchannel=Transformer_nchannel)
    training_dates_infile = get_data_recording_filenname(outdir=indir,evaluation_type=evaluation_type,file_target='TrainingDatesRecording',typeName=typeName,nchannel=nchannel,description=special_name,width=width,height=height,depth=depth,d_model=d_model,n_head=n_head,ffn_hidden=ffn_hidden,num_layers=num_layers,max_len=max_len,begindate=begindates,enddate=enddates,entity=entity,project=project,sweep_id=sweep_id,CNN_nchannel=CNN_nchannel,Transformer_nchannel=Transformer_nchannel)
    sites_lat_infile = get_data_recording_filenname(outdir=indir,evaluation_type=evaluation_type,file_target='SitesLatRecording',typeName=typeName,nchannel=nchannel,description=special_name,width=width,height=height,depth=depth,d_model=d_model,n_head=n_head,ffn_hidden=ffn_hidden,num_layers=num_layers,max_len=max_len,begindate=begindates,enddate=enddates,entity=entity,project=project,sweep_id=sweep_id,CNN_nchannel=CNN_nchannel,Transformer_nchannel=Transformer_nchannel)
    sites_lon_infile = get_data_recording_filenname(outdir=indir,evaluation_type=evaluation_type,file_target='SitesLonRecording',typeName=typeName,nchannel=nchannel,description=special_name,width=width,height=height,depth=depth,d_model=d_model,n_head=n_head,ffn_hidden=ffn_hidden,num_layers=num_layers,max_len=max_len,begindate=begindates,enddate=enddates,entity=entity,project=project,sweep_id=sweep_id,CNN_nchannel=CNN_nchannel,Transformer_nchannel=Transformer_nchannel)

    if not os.path.isfile(obs_data_infile):
        raise ValueError('The {} file does not exist!'.format(obs_data_infile))
    if not os.path.isfile(final_data_infile):
        raise ValueError('The {} file does not exist!'.format(final_data_infile))
    #if not os.path.isfile(geo_data_infile):
    #    raise ValueError('The {} file does not exist!'.format(geo_data_infile))
    if not os.path.isfile(sites_infile):
        raise ValueError('The {} file does not exist!'.format(sites_infile))
    if not os.path.isfile(dates_infile):
        raise ValueError('The {} file does not exist!'.format(dates_infile))
    #if not os.path.isfile(training_obs_data_infile):
    #    raise ValueError('The {} file does not exist!'.format(training_obs_data_infile))
    #if not os.path.isfile(training_final_data_infile):
    #    raise ValueError('The {} file does not exist!'.format(training_final_data_infile))
    #if not os.path.isfile(training_sites_infile):
    #    raise ValueError('The {} file does not exist!'.format(training_sites_infile))
    #if not os.path.isfile(training_dates_infile):
    #    raise ValueError('The {} file does not exist!'.format(training_dates_infile))
    if not os.path.isfile(sites_lat_infile):
        raise ValueError('The {} file does not exist!'.format(sites_lat_infile))
    if not os.path.isfile(sites_lon_infile):
        raise ValueError('The {} file does not exist!'.format(sites_lon_infile))
    obs_data_recording = np.load(obs_data_infile)
    final_data_recording = np.load(final_data_infile)
    #geo_data_recording = np.load(geo_data_infile)
    sites_recording = np.load(sites_infile)
    dates_recording = np.load(dates_infile)
    #training_obs_data_recording = np.load(training_obs_data_infile)
    #training_final_data_recording = np.load(training_final_data_infile)
    training_sites_recording = np.load(training_sites_infile)
    training_dates_recording = np.load(training_dates_infile)
    sites_lat_array = np.load(sites_lat_infile)
    sites_lon_array = np.load(sites_lon_infile)
    
    return final_data_recording, obs_data_recording, sites_recording, dates_recording, sites_lat_array, sites_lon_array, training_sites_recording, training_dates_recording


def load_BLISCO_sites_indices(version,type_Name,evaluation_type,BLISCO_training_begin_date,BLISCO_training_end_date,
                              nchannel,description,**args):
    ## This function is going to load the BLISCO sites indices for each model and each fold
    indir = '/s.siyuan/my-projects2/Projects/Daily_PM25_DL_2024/code/Training_Validation_Estimation/' + '{}/{}/Results/results-DataRecording/{}/'.format(species, version,evaluation_type)
    if not os.path.isdir(indir):
        raise ValueError('The {} directory does not exist!'.format(indir))
    infile = get_data_recording_filenname(outdir=indir,evaluation_type=evaluation_type,file_target='BLISCO_Sites_Indices',typeName=type_Name,
                                           begindate=BLISCO_training_begin_date,enddate=BLISCO_training_end_date,nchannel=nchannel,description=description,**args)
    if not os.path.isfile(infile):
        raise ValueError('The {} file does not exist!'.format(infile))
    BLISCO_sites_location_dic = np.load(infile,allow_pickle=True).item()
    valid_site_lat = BLISCO_sites_location_dic['valid_site_lat']
    valid_site_lon = BLISCO_sites_location_dic['valid_site_lon']
    BLISCO_index = BLISCO_sites_location_dic['BLISCO_index']
    return valid_site_lat, valid_site_lon, BLISCO_index