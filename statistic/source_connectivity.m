%% Computes connectivity at the source level from MEG data

clc; clear;

datapath = "../../HCP-MEG/meg_extracted"; % path to the HCP resting-state MEG and anatomical data
taskdatapath = "../../HCP-MEG/meg_extracted_task"; % path to the HCP task MEG data
savepath = "../../statistics/conn";

addpath '../../fieldtrip-20240123'; % fieldtrip is used for source reconstruction
ft_defaults

%% Get HCP subject ids
subjects = dlmread("../utility_files/hcp_participants.txt"); % Subject file comprising all HCP MEG participants
nsubj = numel(subjects);

%% Frequency bands in which connectivity is computed
fbands = {[2,4], [4,8], [8,13], [13,20], [20,30], [30,45]};
fbandnames = ["delta"; "theta"; "alpha"; "beta_low"; "beta_high"; "gamma"]; 

%% Select frequency band by k
k = 1;
fband = fbands{k};
fbandname = fbandnames(k);

%% Select the wanted functional connectivity metrics
methods = ["plv"; "iplv"; "aec"; "plm"];
n_methods = size(methods, 1);

% Select the condition to be processed
% resting-state session (3-5), working-memory sessions (6-7), story-math sessions (8-9)
icond1 = 3
icond2 = 5

%% Select the number of original data trials to preprocess, target time + 15s
% Originally, restin has trials of 2s, wrkmem trials of ~4s, and storym trials of ~5.5s
% --> restin 98 trials ~ 3min 15s , wrkmem 49 trials ~ 3min15s, storym 35 trials ~ 3min15s
n_originaltrials = 98

%% Select the number of trials used for connectivity calculation
% Trials are 4s --> 45 trials = 3min
n_conntrials = 45;
time_info = "min3";

%% If processing story-math data, select whether story=1 or math=2 connectivity is computed
% Resulting filenames contain 8-9 for story and 10-11 for math condition
storymath_type = 1

%% Load AAL atlas and interpolate onto the hcp standard sourcemodel
aal_ft = ft_read_atlas('../../fieldtrip-20240123/template/atlas/aal/ROI_MNI_V4.nii');
aal_ft = ft_convert_units(aal_ft, 'cm');

load("../../megconnectome-3.0/template/standard_sourcemodel3d8mm.mat", 'sourcemodel');
sourcemodel = ft_convert_units(sourcemodel, 'cm');

s = rmfield(sourcemodel, 'dim');
cfg = [];
cfg.interpmethod = 'nearest';
cfg.parameter = 'tissue';
cfg.showcallinfo = 'no';
aal_ft_int = ft_sourceinterpolate(cfg, aal_ft, s);

nrois = numel(aal_ft_int.tissuelabel); % number of ROIs
source_roi = aal_ft_int.tissue; % list of sources and corresponding ROIs

%% Loop over the subjects
for subj = 1:nsubj
   
    subj_id = num2str(subjects(subj));
    
    %% Load sourcemodel and headmodel
    if subj_id == "100307"
        anatomyfolder = fullfile(datapath, sprintf("%s_2", subj_id), 'MEG', 'anatomy');
    else
        anatomyfolder = fullfile(datapath, subj_id, 'MEG', 'anatomy');
    end

    load(fullfile(anatomyfolder, sprintf("%s_MEG_anatomy_sourcemodel_3d8mm.mat", subj_id)), 'sourcemodel3d'); 
    sourcemodel = ft_convert_units(sourcemodel3d, 'cm');  

    load(fullfile(anatomyfolder, sprintf("%s_MEG_anatomy_headmodel.mat", subj_id)), 'headmodel');
    headmodel = ft_convert_units(headmodel, 'cm');       
    
    %% Loop over the recording sessions
    for itask = icond1:1:icond2
        
        %% Load preprocessed MEG data
        try
            if itask == 3 | itask == 4 | itask == 5
				load(fullfile(datapath, subj_id, 'MEG', 'Restin', 'rmegpreproc', sprintf("%s_MEG_%d-Restin_rmegpreproc.mat", subj_id, itask)), 'data');
			elseif itask == 6 | itask == 7
				load(fullfile(taskdatapath, subj_id, 'MEG', 'Wrkmem', 'tmegpreproc', sprintf("%s_MEG_%d-Wrkmem_tmegpreproc_TIM.mat", subj_id, itask)), 'data');
            elseif itask == 8 | itask == 9
				load(fullfile(taskdatapath, subj_id, 'MEG', 'StoryM', 'tmegpreproc', sprintf("%s_MEG_%d-StoryM_tmegpreproc_TEV.mat", subj_id, itask)), 'data');
			end
        catch
            disp(strcat(subj_id, " has no MEG data"))
            continue
        end
        

		%% For story-math data, select task subtype 1 = STORY, 2 = MATH
        if itask == 8 | itask == 9
			data.trial = data.trial(data.trialinfo(:,2) == storymath_type);
		end
		
		data.trial = data.trial(1:n_originaltrials);
        
        %% Compute spatial filters

        % Trials are combined into one timeseries containing the entire measurement session
        dummydata = data;
        dummydata.trial = {cell2mat(data.trial)};
        dummydata.time = {[1:size(dummydata.trial{1},2)]/data.fsample};
        dummydata.sampleinfo = [1 size(dummydata.trial{1},2)];
        cfg = [];
        cfg.covariance = 'yes';
        cfg.keeptrials = 'no';
        cfg.removemean = 'no';
        cfg.showcallinfo = 'no';
        data_full = ft_timelockanalysis(cfg, dummydata);

        cfg = [];
        cfg.grad = data.grad;
        cfg.headmodel = headmodel;
        cfg.sourcemodel = sourcemodel;
        cfg.normalize = 'yes';
        cfg.unit = 'cm';
        cfg.method = 'lcmv';
        cfg.lcmv.fixedori = 'yes';
        cfg.lcmv.keepfilter = 'yes';
        cfg.lcmv.keepmom = 'no';
        cfg.showcallinfo = 'no';
        source = ft_sourceanalysis(cfg, data_full);  

        %% Compute ROI timeseries
        
        fs = dummydata.fsample;

        sensordata = dummydata.trial{1};
        nsamples = size(sensordata, 2);
        
        roidata = zeros(nsamples, nrois);
        for roi = 1:nrois
            ids = find(source_roi==roi);    
            roi_filters = cell2mat(source.avg.filter(ids)); % spatial filters for the source within a ROI
            sourcesignals = transpose(roi_filters*sensordata); % signals of the sources within a ROI
            % Take 1st principal component to represent the ROI
            [~, score, ~] = pca(sourcesignals, 'NumComponents', 1);
            roidata(:, roi) = score;
        end
        
        % Create 8s trials out of which 2s in beginning and end are for padding
        roidata = create_trials(roidata, fs);
        
        ntrials = size(roidata.trial, 2);
        if ntrials < n_conntrials
            trial_msg = sprintf('%s_has_too_little_data', subj_id);
            disp(trial_msg)
            continue
        end
        
        %% Filter trials into a frequency band, apply hilbert transform and cut the padding out
        
        roidata_filt = {};
        tristart = 1 + fix(fs*2);
        triend = 1 + fix(fs*6);
        for triali = 1:n_conntrials
            temp = apply_filter(roidata.trial{triali}, fbandname, fband, fs);
            temp = hilbert(temp);
            roidata_filt.trials{triali} = temp(tristart:triend,:);
        end
        
        %% Compute connectivity
        %% Loop over methods and trials
        
        fprintf(sprintf("Computing connectivity for subject=%s\n", subj_id));
        
        for m = 1:n_methods
            conn = zeros(n_conntrials, nrois, nrois);
            for triali = 1:n_conntrials
                conn(triali,:,:) = compute_connectivity(methods(m), roidata_filt.trials{triali}, nrois, fs);
            end
            conn_mean = mean(conn,1);
            conn_mean = squeeze(conn_mean);
            mkdir(fullfile(savepath, time_info, methods{m}, fbandname, subj_id));
			if storymath_type == 2 % Separates story condition from math condition
				writematrix(conn_mean, fullfile(savepath, time_info,  methods{m}, fbandname, subj_id, sprintf('%s_%d.txt', subj_id, itask+2)));
            else
				writematrix(conn_mean, fullfile(savepath, time_info, methods{m}, fbandname, subj_id, sprintf('%s_%d.txt', subj_id, itask)));
			end
        end
    end
end
