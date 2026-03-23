runid = config["cv_folds"]
chaini = config["chains"]

rule all:
    input:
        expand("../../../../model_output/rest_spectra_fold{run_index}_chain{chain}.pkl",
        run_index = runid, chain=chaini)

rule runBrrr:
    params:
        cv_fold = "{runid}",
        chain = "{chaini}"
    output:
        "../../../../model_output/rest_spectra_fold{runid}_chain{chaini}.pkl"
    script:
        "./run_cv_spec_brrr.py"