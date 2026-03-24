from uncertainty_func.iostream import load_BLISCO_recording, load_BLISCO_sites_indices
import numpy as np
#=================================================
# STEP 1: LOAD BLISCO DATA; Do this in the main function
#=================================================


#================================================
# STEP 2: PREPARE BLISCO DATA
#================================================
# We use the BLISCO_index to find the sites in the BLISCO testing and training datasets
# for each year and each fold. We use normalized_TrainingDatasets to get the training input matrix
# for the final results and observations, we use the final_data_recording and obs_data_recording
# make sure the order of the sites is the same as the order in the training datasets and testing datasets.
def _get_BLISCO_indices_in_full_sites(valid_site_lat, valid_site_lon, sites_lat_array, sites_lon_array):
    partial = np.column_stack([valid_site_lat, valid_site_lon])                                                                                                                                                              
    full    = np.column_stack([sites_lat_array, sites_lon_array])                                                                                                                                                            
                                                                                                                                                                                                                            
    # Pairwise distances (M x N), find index in full for each partial site                                                                                                                                                   
    diffs = np.linalg.norm(full[:, None, :] - partial[None, :, :], axis=2)                                                                                                                                                   
    indices = np.argmin(diffs, axis=0)  
    return indices

def find_corresponding_input_matrix(ifold,valid_site_lat, valid_site_lon, BLISCO_index,  sites_lat_array, sites_lon_array,
                                    begindate,enddate,
                                    final_data_recording, obs_data_recording, sites_recording, dates_recording, 
                                    normalized_TrainingDatasets ):
    ## Since we are doing in every year, the recording of the sites in each year only has part of the full list,
    ## so we need to find the indices of the sites in the full list that correspond to the sites in the recording. We can use the lat and lon to find the indices.
    indices = _get_BLISCO_indices_in_full_sites(valid_site_lat, valid_site_lon, sites_lat_array, sites_lon_array) # i - index in valid sites; indices[i] - index in full sites
    ## Test sites indices 
    test_indices = np.where(BLISCO_index[ifold]==1)[0] # len(BLISCO_index[ifold]) is the same as the number of valid sites in the recording, which is the same as the length of valid_site_lat and valid_site_lon
    train_indices = np.where(BLISCO_index[ifold]==-1)[0]
    dates_index = np.where((dates_recording>=begindate) & (dates_recording<=enddate))[0]
    
    test_obsPM_list = []
    test_finalPM_list = []
    test_training_input_list = []
    test_dates_list = []
    test_lat_list = []
    test_lon_list = []
    for index in test_indices:
        site_positions = np.where(sites_recording[dates_index]==indices[index])[0]
        test_obsPM_list.append(obs_data_recording[dates_index][site_positions])
        test_finalPM_list.append(final_data_recording[dates_index][site_positions])
        test_training_input_list.append(normalized_TrainingDatasets[str(indices[index])]['data'])
        test_dates_list.append(dates_recording[dates_index][site_positions])
        n = site_positions.shape[0]
        test_lat_list.append(np.full(n, sites_lat_array[indices[index]]))
        test_lon_list.append(np.full(n, sites_lon_array[indices[index]]))
    test_obsPM_list = np.concatenate(test_obsPM_list, axis=0)
    test_finalPM_list = np.concatenate(test_finalPM_list, axis=0)
    test_training_input_list = np.concatenate(test_training_input_list, axis=0)
    test_dates_list = np.concatenate(test_dates_list, axis=0)
    test_lat_list = np.concatenate(test_lat_list, axis=0)
    test_lon_list = np.concatenate(test_lon_list, axis=0)

    train_training_input_list = []
    for index in train_indices:
        train_training_input_list.append(normalized_TrainingDatasets[str(indices[index])]['data'])
    train_training_input_list = np.concatenate(train_training_input_list, axis=0)
    return test_obsPM_list, test_finalPM_list, test_training_input_list, train_training_input_list, test_dates_list, test_lat_list, test_lon_list