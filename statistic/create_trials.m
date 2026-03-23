function [meg] = create_trials(roidata, fs)
    epoch_len = fix(fs*8);
    epoch_half = fix(epoch_len/2);
    meg.trial = {};
    epoch_start = 1;
    epoch_end = epoch_start+epoch_len;
    i = 1;
    x = false;
    while x ~= true
        meg.trial{i} = roidata(epoch_start:epoch_end, :);
        epoch_start = epoch_start + epoch_half;
        epoch_end = epoch_end + epoch_half;
        disp(epoch_end-epoch_start)
        i = i + 1;
        if epoch_end > size(roidata,1)
            x = true;
        end
    end
end