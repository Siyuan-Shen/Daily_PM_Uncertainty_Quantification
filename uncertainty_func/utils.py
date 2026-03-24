Pathbegin_YEAR = 2018
Pathend_YEAR = 2023
AVD_OBS_version = 'AVD_d20250804' # 'AVD_d20240814' 'AVD_d20250804'
AVD_GEO_version = 'vAOD20240322vGEO20241212' # 'vAOD20251119vGEO20251120' # 'vAOD20240322vGEO20241212' # 
GCHP_version = 'CombinedAOD_GL_v20251119'

Use_AOD_nan_values_filtered_Obs = False ## True: use the AOD that is not filled to filter the obs, high quality geophysical a priori; False: use the filled AOD
Include_NAPS = True ### True: include NAPS data; False: not include NAPS data
NAPS_version = 'NAPS_20250807' # 'NAPS_20250807', 'NAPS-20240813'

if Include_NAPS:
    observation_data_NAPS_insertion = NAPS_version
    geophysical_data_NAPS_insertion = NAPS_version
    training_data_NAPS_insertion = NAPS_version
else:
    observation_data_NAPS_insertion = 'No_NAPS'
    geophysical_data_NAPS_insertion = 'No_NAPS'
    training_data_NAPS_insertion = 'No_NAPS'

if Use_AOD_nan_values_filtered_Obs:
    observation_data_insertion = '_AODFiltered_{}'.format(AVD_GEO_version)
    geophysical_data_insertion = 'Filter_AOD_nan_obs'
    training_data_insertion = 'Filter_AOD_nan_obs'
else:
    observation_data_insertion = ''
    geophysical_data_insertion = 'Filled_AOD'
    training_data_insertion = 'Filled_AOD'

normalize_type = 'Gaussian' # 'Gaussian' this is learning object 
training_data_normalization_type = 'Gaussian' # this is for the training matrix

ResNet3D_depth = 3
CNN3D_Training_infiles = f'/s.siyuan/s3/my-projects2/Projects/Daily_PM25_DL_2024/data/Training_Datasets/{AVD_OBS_version}/{training_data_NAPS_insertion}/{AVD_GEO_version}/{training_data_insertion}/3DCNN/{Pathbegin_YEAR}-{Pathend_YEAR}/CNN_training_datasets_{{}}_3x5x5_{Pathbegin_YEAR}0101-{Pathend_YEAR}1231.npy'
CNN_Training_infiles = f'/s.siyuan/s3/my-projects2/Projects/Daily_PM25_DL_2024/data/Training_Datasets/{AVD_OBS_version}/{training_data_NAPS_insertion}/{AVD_GEO_version}/{training_data_insertion}/2DCNN/{Pathbegin_YEAR}-{Pathend_YEAR}/CNN_training_datasets_{{}}_5x5_{Pathbegin_YEAR}0101-{Pathend_YEAR}1231.npy'
ground_observation_data_dir     = f'/s.siyuan/s3/my-projects2/Projects/Daily_PM25_DL_2024/data/GroundBased_Observations/{AVD_OBS_version}/{observation_data_NAPS_insertion}/'
geophysical_species_data_dir    = f'/s.siyuan/s3/my-projects2/Projects/Daily_PM25_DL_2024/data/Geophysical_PM25_Bias_Datasets/{AVD_OBS_version}/{geophysical_data_NAPS_insertion}/{AVD_GEO_version}/{geophysical_data_insertion}/{Pathbegin_YEAR}-{Pathend_YEAR}/'
geophysical_biases_data_dir     = f'/s.siyuan/s3/my-projects2/Projects/Daily_PM25_DL_2024/data/Geophysical_PM25_Bias_Datasets/{AVD_OBS_version}/{geophysical_data_NAPS_insertion}/{AVD_GEO_version}/{geophysical_data_insertion}/{Pathbegin_YEAR}-{Pathend_YEAR}/'
ground_observation_data_infile  = f'daily_PM25_data{observation_data_insertion}_{Pathbegin_YEAR}0101-{Pathend_YEAR}1231.npy'
geophysical_species_data_infile = 'geophysical_PM25_datasets.npy'
geophysical_biases_data_infile  = 'geophysical_bias_datasets.npy'

Apply_CNN_architecture = False
Apply_3D_CNN_architecture = True
MoE_Settings = False
MoE_num_experts = 4
MoCE_Settings = True
MoCE_num_experts = 4
Apply_Transformer_architecture = False
Apply_CNN_Transformer_architecture = False

start_date = 20180101
end_date = 20231231
species = 'PM25'
total_channel_names = ["tSATAOD", "tSATPM25", 
                "scsg_GCHP_PM25", "scsg_GCHP_SO4", "scsg_GCHP_NH4", "scsg_GCHP_NIT", "scsg_GCHP_POA", "scsg_GCHP_SOA", "scsg_GCHP_DST", "scsg_GCHP_SSLT",
                "PBLH", "RH", "PRECTOT", "T2M", "V10M", "U10M", "PS", 
                "NH3_anthro_emi", "SO2_anthro_emi", "NO_anthro_emi", "OC_anthro_emi",
                "BC_anthro_emi",  "DST_offline_emi", "SSLT_offline_emi",
                "Urban_Builtup_Lands", 'Grasslands','Evergreen-Broadleaf-Forests',
               "elevation", "Population", "lat", "lon", "sin_days", "cos_days",
               "ocfire", "pm2p5fire", "mami", "tcfire",]
PCA_SAVE_DIR = "./data/PCA_results/" # This is for the PCA data
PCA_threshold = 0.95

Mahalanobis_Distances_save_dir = "./data/Mahalanobis_Distances/" # This is for the Mahalanobis distances data



def Get_typeName(bias, normalize_bias, normalize_species, absolute_species, log_species, species):
    if bias == True:
        typeName = '{}-bias'.format(species)
    elif normalize_bias:
        if normalize_type == 'Gaussian':
            typeName = 'GaussianNormalized-{}-bias'.format(species)
        elif normalize_type == 'MinMax':
            typeName = 'MinMaxNormalized-{}-bias'.format(species)
    elif normalize_species == True:
        if normalize_type == 'Gaussian':
            typeName = 'GaussianNormalized-{}'.format(species)
        elif normalize_type == 'MinMax':
            typeName = 'MinMaxNormalized-{}'.format(species)
    elif absolute_species == True:
        typeName = 'Absolute-{}'.format(species)
    elif log_species == True:
        typeName = 'Log-{}'.format(species)
    return  typeName