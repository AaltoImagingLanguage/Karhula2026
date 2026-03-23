freq = config["freq_band"]
runid = config["cv_folds"]
chaini = config["chains"]

rule all:
    input:
        expand("../../../../model_output/rest_plv_{freqband}_fold{run_index}_chain{chain}.pkl",
        freqband=freq, run_index = runid, chain=chaini)

rule runBrrr:
    params:
        freq_band = lambda wildcards: wildcards.freq,
        cv_fold = "{runid}",
        chain = "{chaini}"
    output:
        "../../../../model_output/rest_plv_{freq}_fold{runid}_chain{chaini}.pkl"
    script:
        "./run_cv_conn_brrr.py"