freq = config["freq_band"]
chaini = config["chains"]
group = config["grp"]
trainN = config["train_n"]

rule all:
    input:
        expand("../../../../model_output/n_{train_n}_group{grp}_plv_{freqband}_chain{chain}.pkl",
        freqband=freq, chain=chaini, grp=group, train_n=trainN)

rule runBrrr:
    params:
        freq_band = lambda wildcards: wildcards.freq,
        chain = "{chaini}",
        grp = "{group}",
        train_n = "{trainN}"
    output:
        "../../../../model_output/n_{trainN}_group{group}_plv_{freq}_chain{chaini}.pkl"
    script:
        "./conn_brrr.py"