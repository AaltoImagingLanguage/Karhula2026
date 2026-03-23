chaini = config["chains"]

rule all:
    input:
        expand("../../../../model_output/n68_rest_spectra_chain{chain}.pkl",
        chain=chaini)

rule runBrrr:
    params:
        chain = "{chaini}"
    output:
        "../../../../model_output/n68_rest_spectra_chain{chaini}.pkl"
    script:
        "./spec_brrr.py"