chaini = config["chains"]
group = config["grp"]
n = config["N"]

rule all:
    input:
        expand("../../../../model_output/n{N}_group{grp}_spectra_chain{chain}.pkl",
        chain=chaini, grp=group, N=n)

rule runBrrr:
    params:
        chain = "{chaini}",
        grp = "{group}",
        N = "{n}"
    output:
        "../../../../model_output/n{n}_group{group}_spectra_chain{chaini}.pkl"
    script:
        "./spec_brrr.py"