def load_data(subj_ids=None, datafolder=None, meas_ids=None, conn=True, scaling=True):
    """
    Inputs: - subj_ids, as a list of int/str
            - datafolder, as a str
            - meas_ids, as a list of int/str
            - conn, boolean of whether connectivity (True) or spectra data is loaded
            - scaling, boolean of whether to scale the features of the data after creating the data matrix
    Output: - matrix of brain metrics shaped (n_subject * n_measurements, n_features)
    """
    import numpy as np
    
    # First define N of subjectes and measurements
    nsubj = len(subj_ids)
    nmeas = len(meas_ids)
            
    # Create a matrix containing given measurement data from all subjects
    Y_mat_exist = False
    row_i = 0
    for s_id in subj_ids:
        for meas in meas_ids:
            datafile = f"{datafolder}{s_id}/{s_id}_{meas}.txt"
            datamat = np.loadtxt(datafile, dtype="float128", delimiter=',')
            
            # Check if data contains NaNs
            if np.isnan(datamat.any()):
                print(f"Data from measurement {meas} for subject {s_id} contains NaN values!!!")
                datamat = np.nantonum(datamat, nan=1)
                
            # Prepare the output matrix
            if Y_mat_exist == False:
                ncol = datamat.shape[1]
                if conn == True:
                    Ymat = np.empty((nsubj*nmeas,int((ncol*ncol-ncol)/2)))
                else:
                    Ymat = np.empty((nsubj*nmeas,int(ncol*datamat.shape[0])))
                Y_mat_exist = True
            
            # Zero diagonal and lower triangle
            if conn == True:
                lowtri_ind = np.tril_indices(datamat.shape[1], k=-1, m=datamat.shape[1])
                datavec = datamat[lowtri_ind]
            else: 
                datavec = np.concatenate(datamat)
            
            # Add to output matrix and increase row index
            Ymat[row_i,:] = datavec
            row_i += 1
    
    # Center and scale the data
    if scaling == True:
        Ymat = Ymat - np.mean(Ymat, axis=0)
        Ymat = np.divide(Ymat, np.std(Ymat, axis=0, ddof=1))
    
    return Ymat
    
# cupy version for running lnBRRR

def load_data_cp(subj_ids=None, datafolder=None, meas_ids=None, conn=True):
    import cupy as cp
    
    # First define N of subjectes and measurements
    nsubj = len(subj_ids)
    nmeas = len(meas_ids)
            
    # Create a matrix containing given measurement data from all subjects
    Y_mat_exist = False
    row_i = 0
    for s_id in subj_ids:
        for meas in meas_ids:
            datafile = f"{datafolder}{s_id}/{s_id}_{meas}.txt"
            datamat = cp.loadtxt(datafile, delimiter=',')
            
            # Check if data contains NaNs
            if cp.isnan(datamat.any()):
                print(f"Data from measurement {meas} for subject {s_id} contains NaN values!!!")
                datamat = cp.nantonum(datamat, nan=1)
                
            # Prepare the output matrix
            if Y_mat_exist == False:
                ncol = datamat.shape[1]
                if conn == True:
                    Ymat = cp.empty((nsubj*nmeas,int((ncol*ncol-ncol)/2)))
                else:
                    Ymat = cp.empty((nsubj*nmeas,int(ncol*21)))
                Y_mat_exist = True
            
            # Zero diagonal and lower triangle
            if conn == True:
                lowtri_ind = cp.tril_indices(datamat.shape[1], k=-1, m=datamat.shape[1])
                datavec = datamat[lowtri_ind]
            else: 
                datavec = cp.concatenate(datamat)
            # Add to output matrix and increase row index
            Ymat[row_i,:] = datavec
            row_i += 1
    
    # Center and scale the data
    Ymat = Ymat - cp.mean(Ymat, axis=0)
    Ymat = cp.divide(Ymat, cp.std(Ymat, axis=0, ddof=1))
    
    return Ymat