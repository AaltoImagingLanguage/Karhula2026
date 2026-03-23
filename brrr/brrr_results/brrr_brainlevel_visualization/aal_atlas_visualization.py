import nibabel as nib
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_hex, Normalize, ListedColormap
from matplotlib.cm import ScalarMappable
from nilearn.plotting import plot_surf_stat_map, plot_surf_roi
from nilearn.image import new_img_like, resample_to_img
from nilearn.datasets import fetch_atlas_aal, fetch_atlas_yeo_2011, load_fsaverage, load_fsaverage_data
from nilearn.surface import SurfaceImage, vol_to_surf

"""
Computes ROI-wise mean weights for the selected AAL atlas ROIs and plot the values at brain level
-For power spectra, option to plot all weights with ax.imshow() is included
-Includes code for plotting the selected AAL atlas ROIs
"""

# Define the condition
rec_condition = 'rest'   # rest, wm, story, math
data_type = 0   # functional connectivity = 0; power spectral density = 1, other = plot the AAL atlas ROIs
plot_type = 0   # applies for data_type = 1 only; 0 = mean weight per ROI, 1 = all weights

fc_metric = 'plv'
freq = 'gamma'

if data_type == 0:
    # Load average gammamatrix over the chains
    filepath = f'../../../../gamma_mats/{rec_condition}_{fc_metric}_{freq}_gammascaled.csv'
    gammamat = np.load(filepath)
    gammamat = np.mean(gammamat, axis=0)

    # Subtract mean from gammamat to finish scaling (Gamma matrices already scaled by standard deviation)
    gammamat = gammamat - gammamat.mean(axis=1, keepdims=True)

    # Create cortical_loadings np arrays that are (n_rois,)
    roi_pairs = np.loadtxt('../../../utility_files/connectivity_roi_pairs.txt', dtype='str', delimiter=' ')
    roi_ind = np.loadtxt("../../../utility_files/selected_ind_conn.txt", dtype="int", delimiter=" ")
    roi_ind = roi_ind - 1

    # Create a zero matrix with for all 6670 roi pairs and ranks, and enter the selected ROIs' pairs values in the matrix
    allrois = np.zeros((10, 6670))
    for iind, ind in enumerate(roi_ind.tolist()):
        allrois[:,ind] = gammamat[:, iind]

    aal_labels = fetch_atlas_aal(version='SPM8').labels
    z_mat = np.zeros((116, 10))
    # Iterate over model components as well as aal_labels and roi pairs to assign model mean weights to included ROIs
    for j in range(0,10):
        for ilbl, lbl in enumerate(aal_labels[1:]):
            temp_vals = []
            for iroi_pair, roi_pair in enumerate(roi_pairs):
                if lbl in roi_pair:
                    temp_vals.append(allrois[j, iroi_pair])
            temp_vals = np.array(temp_vals)
            if temp_vals[temp_vals != 0].shape[0] > 0:
                z_mat[ilbl, j] = np.mean(temp_vals[temp_vals != 0])  # Ignoring zero to not take excluded ROI's zeros into mean computation
            else:
                z_mat[ilbl, j] = 0
                
    # Load AAL atlas (116 ROIs)
    aal = fetch_atlas_aal(version='SPM8')
    aal_img = nib.load(aal.maps)
    aal_labels = aal.labels  # List of labels
    aal_inds = np.array(aal.indices, dtype='int').tolist() # List of indices

    # Load Yeo 7-network atlas
    yeo = fetch_atlas_yeo_2011()
    yeo_img = nib.load(yeo.thick_7)

    fsaverage = load_fsaverage("fsaverage7")
    fsaverage_meshes = load_fsaverage("fsaverage7")
    fsaverage_sulcal = load_fsaverage_data(data_type='sulcal', mesh='fsaverage7')

    # Resample AAL to the Yeo image space
    aal_resampled = resample_to_img(aal_img, yeo_img, interpolation='nearest')  

    # Get data as numpy arrays
    aal_data = aal_resampled.get_fdata().squeeze()

    # Zero out excluded ROIs and create one-based indexing for the AAL
    inds_of_interest = [2001,2002,2101,2102,2201,2202,2301,2302,2311,2312,2331,2332,2401,2402,2601,2602,4001,4002,4011,4012,4021,4022,5001,5002,5011,5012,5021,5022,5101,5102,5201,5202,5301,5302,5401,5402,6001,6002,6101,6102,6201,6202,6211,6212,6221,6222,6301,6302,6401,6402,8101,8102,8111,8112,8121,8122,8201,8202,8211,8212,8301,8302]
    aal_new = np.zeros_like(aal_data)
    z_indices = []
    one_based_ind = 1
    new_indices = [0]
    new_names = ['Background']
    for i_ind, ind in enumerate(aal_inds[1:]):
        if ind in inds_of_interest:
            z_indices.append(i_ind)
            new_indices.append(one_based_ind)
            aal_new = aal_new + np.where(aal_data == ind, one_based_ind, 0)
            one_based_ind += 1
            new_names.append(aal_labels[i_ind+1])
            
    aal_new_img = nib.Nifti1Image(aal_new, affine=aal_resampled.affine)

    vol_to_surf_kwargs={'interpolation': 'nearest_most_frequent'}
    aal_atlas = SurfaceImage.from_volume(fsaverage['pial'], aal_new_img, fsaverage['white_matter'],
                                         **vol_to_surf_kwargs)

    # Plot the mean Z-scores of the first three components
    for icomp in range(0,3):
        z_values = z_mat[:, icomp].tolist()
        chosen = [z_values[zind] for zind in z_indices]
        z_values = [0] + chosen
        
        abs_max = np.nanmax(np.abs(z_values))
        cmap = plt.get_cmap("PiYG")
        norm = Normalize(vmin=-abs_max, vmax=abs_max)
        hex_colors = [to_hex(cmap(norm(z))) for z in z_values] # Changes the plotted color according to the mean z-scored weight within the ROIs
        # create a LUT for ROIs that contains the mean z-scored weights as hex colors
        lut_df = pd.DataFrame({
        "index": new_indices,
        "name": new_names,
        "color": hex_colors
        })
        
        for hemi in ['left', 'right']:
            for view in ['lateral', 'medial']:
                fig = plot_surf_roi(roi_map=aal_atlas, hemi=hemi, view=view,
                              bg_map=fsaverage_sulcal, bg_on_data=True, avg_method='mean', colorbar=False,
                              title=f'Average factor loading ({hemi},{view})', darkness=0.5, cmap=lut_df)
                ax = fig.axes[0]
                sm = ScalarMappable(cmap=cmap, norm=norm)
                sm.set_array([])
                cb = plt.colorbar(sm, ax=fig.axes, shrink=0.5, pad=0.02)
                cb.set_label("Average Z-value", rotation=270, labelpad=15)
                for coll in ax.collections:
                    coll.set_rasterized(True)
                plt.savefig(f"../../../../plots/aal_{task_cond}/{fc_metric}_{freq}_component{icomp+1}_mean_weights_ALL_{hemi}_{view}.pdf", format='pdf', dpi=600, bbox_inches='tight')
                plt.close()

elif data_type == 1:
    # Load and average gammamatrix over the chains
    filepath = f'../../../../gamma_mats/{rec_condition}_spectra_gammascaled.npy'
    gammamat = np.load(filepath)
    gammamat = np.mean(gammamat, axis=0)

    # Subtract mean from gammamat to finish scaling (Gamma rows already scaled by standard deviation by precomputation! This transforms the weights to Z-score)
    gammamat = gammamat - gammamat.mean(axis=1, keepdims=True)
    
    if plot_type == 0:
        # Create cortical_loadings np arrays that are (n_rois,)
        roi_pairs = np.loadtxt('../../../utility_files/spec_roi_fband_pairs.txt', dtype='str', delimiter=' ')
        roi_ind = np.loadtxt("../../../utility_files/selected_ind_spec.txt", dtype="int", delimiter=" ")
        roi_ind = roi_ind - 1

        # Create a zero matrix with for all 2436 (116 ROIs * 21 freq. bins) roi-fband pairs and ranks, and enter the selected ROIs' pairs values in the matrix
        allrois = np.zeros((10, 2436))
        for iind, ind in enumerate(roi_ind.tolist()):
            allrois[:,ind] = gammamat[:, iind]

        aal_labels = fetch_atlas_aal(version='SPM8').labels
        z_mat = np.zeros((116, 10))
        # Iterate over model components as well as aal_labels and roi pairs to compute sum of influential pairs for each roi at each component
        for j in range(0,10):
            for ilbl, lbl in enumerate(aal_labels[1:]):
                temp_vals = []
                for iroi_pair, roi_pair in enumerate(roi_pairs):
                    if lbl in roi_pair:
                        temp_vals.append(allrois[j, iroi_pair])
                temp_vals = np.array(temp_vals)
                if temp_vals[temp_vals != 0].shape[0] > 0:
                    z_mat[ilbl, j] = np.mean(temp_vals[temp_vals != 0])  # Ignoring zero to not take excluded ROI's zeros into mean computation
                else:
                    z_mat[ilbl, j] = 0
                    
        # Load AAL atlas (116 ROIs)
        aal = fetch_atlas_aal(version='SPM8')
        aal_img = nib.load(aal.maps)
        aal_labels = aal.labels  # List of labels
        aal_inds = np.array(aal.indices, dtype='int').tolist() # List of indices

        # Load Yeo 7-network atlas
        yeo = fetch_atlas_yeo_2011()
        yeo_img = nib.load(yeo.thick_7)

        fsaverage = load_fsaverage("fsaverage7")
        fsaverage_meshes = load_fsaverage("fsaverage7")
        fsaverage_sulcal = load_fsaverage_data(data_type='sulcal', mesh='fsaverage7')

        # Resample AAL to the Yeo image space
        aal_resampled = resample_to_img(aal_img, yeo_img, interpolation='nearest')

        # Get data as numpy arrays
        aal_data = aal_resampled.get_fdata().squeeze()

        # Zero out ROIs that were excluded and create one-based indexing for the AAL
        inds_of_interest = [2001,2002,2101,2102,2201,2202,2301,2302,2311,2312,2331,2332,2401,2402,2601,2602,4001,4002,4011,4012,4021,4022,5001,5002,5011,5012,5021,5022,5101,5102,5201,5202,5301,5302,5401,5402,6001,6002,6101,6102,6201,6202,6211,6212,6221,6222,6301,6302,6401,6402,8101,8102,8111,8112,8121,8122,8201,8202,8211,8212,8301,8302]
        aal_new = np.zeros_like(aal_data)
        z_indices = []
        one_based_ind = 1
        new_indices = [0]
        new_names = ['Background']
        for i_ind, ind in enumerate(aal_inds[1:]):
            if ind in inds_of_interest:
                z_indices.append(i_ind)
                new_indices.append(one_based_ind)
                aal_new = aal_new + np.where(aal_data == ind, one_based_ind, 0)
                one_based_ind += 1
                new_names.append(aal_labels[i_ind+1])
                
        aal_new_img = nib.Nifti1Image(aal_new, affine=aal_resampled.affine)

        vol_to_surf_kwargs={'interpolation': 'nearest_most_frequent'}
        aal_atlas = SurfaceImage.from_volume(fsaverage['pial'], aal_new_img, fsaverage['white_matter'],
                                             **vol_to_surf_kwargs)

        # Plot the average Z-values of the first three components in their corresponding ROIs
        for icomp in range(0,3):
            z_values = z_mat[:, icomp].tolist()
            chosen = [z_values[zind] for zind in z_indices]
            z_values = [0] + chosen
            
            abs_max = np.nanmax(np.abs(z_values))
            cmap = plt.get_cmap("PiYG")
            norm = Normalize(vmin=-abs_max, vmax=abs_max)
            hex_colors = [to_hex(cmap(norm(z))) for z in z_values]
            
            lut_df = pd.DataFrame({
            "index": new_indices,
            "name": new_names,
            "color": hex_colors
            })
            
            for hemi in ['left', 'right']:
                for view in ['lateral', 'medial']:
                    fig = plot_surf_roi(roi_map=aal_atlas, hemi=hemi, view=view,
                                  bg_map=fsaverage_sulcal, bg_on_data=True, avg_method='mean', colorbar=False,
                                  title=f'Average factor loading ({hemi},{view})', darkness=0.5, cmap=lut_df)
                    ax = fig.axes[0]
                    sm = ScalarMappable(cmap=cmap, norm=norm)
                    sm.set_array([])
                    cb = plt.colorbar(sm, ax=fig.axes, shrink=0.5, pad=0.02)
                    cb.set_label("Average Z-value", rotation=270, labelpad=15)
                    for coll in ax.collections:
                        coll.set_rasterized(True)
                    plt.savefig(f"../../../../plots/aal_{task_cond}/spectra_component{icomp+1}_mean_weights_ALL_{hemi}_{view}.pdf", format='pdf', dpi=600, bbox_inches='tight')
                    plt.close()
    
    elif plot_type == 1:
        # ROIs in order for plotting
        ordered_roi = np.loadtxt('../../../utility_files/ordered_roi.txt', dtype='str')
        order_l = ordered_roi[0:31]
        order_r = ordered_roi[31:62]
        order_r = np.flip(order_r)

        rois = np.loadtxt('../../../utility_files/spec_roi_fband_pairs.txt', dtype='str', delimiter=' ')
        goodind = np.loadtxt("../../../utility_files/selected_ind_spec.txt", dtype="int", delimiter=" ")
        goodind = goodind - 1
        rois = rois[goodind]

        # Plot all weights for each component
        for icomp in range(0,10):
            # Prepare the figure
            fig, axs = plt.subplots(1, 2, constrained_layout = True)
            ind = 0

            abs_max = np.nanmax(np.abs(gammamat[icomp,:]))
            cmap = matplotlib.cm.PiYG
            norm = matplotlib.colors.Normalize(vmin=-abs_max, vmax=abs_max)
            
            # Create weight matrix for each hemisphere
            admat1 = np.zeros((31,21))
            admat2 = np.zeros((31,21))
            
            ind_l = 0
            ind_r = 30
            for i in range(0,62):
                if ordered_roi[i].split('_')[-1] == 'L':
                    bools = np.char.startswith(rois, ordered_roi[i])
                    boolind = np.argwhere(bools == True).flatten()
                    admat1[ind_l,:] = gammamat[icomp, boolind]
                    ind_l += 1
                else:    
                    bools = np.char.startswith(rois, ordered_roi[i])
                    boolind = np.argwhere(bools == True).flatten()
                    admat2[ind_r,:] = gammamat[icomp, boolind]   # removed np.flip()
                    ind_r -= 1
            
            # Plot the hemisphere weight matrices
            ax = axs.flatten()[ind] 
            labels_y = order_l
            labels_x = ["1-3", "3-5.2", "5.2-7.6", "7.6-10.2", "10.2-13", "13-16", "16-19.2", "19.2-22.6", "22.6-26.2", "26.2-30", "30-34", "34-38.2", "38.2-42.6", "42.6-47.2", "52-54.8", "54.8-59.8", "59.8-65", "65-70.4", "70.4-76", "76-81.8", "81.8-87.8"]
            im = ax.imshow(admat1, vmin=-abs_max, vmax=abs_max, cmap='PiYG')
            ax.set_xticks(range(len(labels_x)), labels = labels_x, rotation=45, ha='right', rotation_mode='anchor')
            ax.set_yticks(range(len(labels_y)), labels = labels_y)
            ax.tick_params(labelsize = 3)
            ind += 1
            
            ax = axs.flatten()[ind]
            labels_y = order_r
            im = ax.imshow(admat2, vmin=-abs_max, vmax=abs_max, cmap='PiYG')
            ax.set_xticks(range(len(labels_x)), labels = labels_x, rotation=45, ha='right', rotation_mode='anchor')
            ax.set_yticks(range(len(labels_y)), labels = labels_y,)
            ax.yaxis.tick_right()
            ax.tick_params(labelsize = 3)
                    
            fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap),
                ax=axs[1], orientation='vertical', label='Z-Score', shrink= 0.5)
                
            fig.savefig(f'../../../../plots/aal_{rec_condition}/{rec_condition}_comp{icomp+1}_spectra_connectivity_allweights.pdf', format='pdf')
                
else:
    # Plot included AAL ROI
    rainbow_cmap = plt.get_cmap('jet').resampled(31)
    unique_colors = [to_hex(rainbow_cmap(i)) for i in np.linspace(0, 1, 31)]

    cmp_temp = plt.get_cmap('Reds')
    colors_frontal = [to_hex(cmp_temp(i)) for i in np.linspace(0.15, 0.8, 6)]       #cmp_temp(np.linspace(0.15, 0.8, 6))
    cmp_temp = plt.get_cmap('Oranges')
    colors_center = [to_hex(cmp_temp(i)) for i in np.linspace(0.15, 0.8, 4)]        #cmp_temp(np.linspace(0.15, 0.8, 4))
    cmp_temp = plt.get_cmap('YlOrBr')
    colors_cingulate = [to_hex(cmp_temp(i)) for i in np.linspace(0.15, 0.6, 3)]     #cmp_temp(np.linspace(0.15, 0.6, 3))
    cmp_temp = plt.get_cmap('Greens')
    colors_temporal = [to_hex(cmp_temp(i)) for i in np.linspace(0.15, 1, 7)]        #cmp_temp(np.linspace(0.15, 1, 7))
    cmp_temp = plt.get_cmap('Blues')
    colors_parietal = [to_hex(cmp_temp(i)) for i in np.linspace(0.15, 1, 5)]        #cmp_temp(np.linspace(0.15, 1, 5))
    cmp_temp = plt.get_cmap('Purples')
    colors_occipital = [to_hex(cmp_temp(i)) for i in np.linspace(0.15, 1, 6)]       #cmp_temp(np.linspace(0.15, 1, 6))

    # Background color (light gray)
    background_color = "#d9d9d9"

    # Repeat each color twice
    colors_temp = colors_frontal + colors_center + colors_cingulate + colors_temporal + colors_parietal + colors_occipital

    # Zero out ROIs that were excluded in the present study, and round to nearest ten to make left and right indices same
    inds_of_interest = [2001,2002,2101,2102,2201,2202,2301,2302,2311,2312,2331,2332,2401,2402,2601,2602,4001,4002,4011,4012,4021,4022,5001,5002,5011,5012,5021,5022,5101,5102,5201,5202,5301,5302,5401,5402,6001,6002,6101,6102,6201,6202,6211,6212,6221,6222,6301,6302,6401,6402,8101,8102,8111,8112,8121,8122,8201,8202,8211,8212,8301,8302]
    aal_new = np.zeros_like(aal_data)
    one_based_ind = 1
    new_indices = [0, 8, 1, 2, 3, 4, 10, 5 ,6, 11, 12, 13, 27, 26, 28, 29, 30, 31, 15, 9, 21, 22, 23, 24, 25, 7, 14, 16, 19, 17, 20, 18]
    new_names = ['Background']

    used_aal_inds = []
    for i_ind, ind in enumerate(aal_inds):
        if ind in inds_of_interest:
            aal_new = aal_new + np.where(aal_data == ind, new_indices[one_based_ind], 0)

            if aal_labels[i_ind][:-2] not in new_names:
                new_names.append(aal_labels[i_ind][:-2])
            else:
                one_based_ind += 1
            
    aal_new_img = nib.Nifti1Image(aal_new, affine=aal_resampled.affine)

    vol_to_surf_kwargs={'interpolation': 'nearest_most_frequent'}
    aal_atlas = SurfaceImage.from_volume(fsaverage['pial'], aal_new_img, fsaverage['white_matter'],
                                         **vol_to_surf_kwargs)
    roi_colors = [background_color]
    for i in new_indices[1:]:
        roi_colors.append(colors_temp[i-1])

    lut_df = pd.DataFrame({
        "index": new_indices,
        "name": new_names,
        "color": roi_colors
    })

    for hemi in ['left', 'right']:
        for view in ['lateral', 'medial']:
            fig = plot_surf_roi(roi_map=aal_atlas, hemi=hemi, view=view,
                          bg_map=fsaverage_sulcal, bg_on_data=True, avg_method='mean', colorbar=True,
                          title=f'Average factor loading ({hemi},{view})', darkness=0.5, cmap=lut_df)
            
            ax = fig.axes[0]

            for coll in ax.collections:
                coll.set_rasterized(True)
            
            plt.savefig(f"../../../../plots/aal_atlas/aal_atlas_{hemi}_{view}.pdf", format='pdf', dpi=600, bbox_inches='tight')
            plt.close()