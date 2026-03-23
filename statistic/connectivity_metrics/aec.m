function aec = aec(roidata)

    analytic = roidata;
    amplitude = abs(analytic); % signal amplitude

    aec = corr(amplitude); % amplitude envelope correlation

end