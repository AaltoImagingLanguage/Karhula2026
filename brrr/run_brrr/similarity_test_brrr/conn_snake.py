freq = config["freq_band"]
chaini = config["chains"]

rule all:
    input:
        expand("../../../../model_output/n68_rest_plv_{freqband}_chain{chain}.pkl",
        freqband=freq, chain=chaini)

rule runBrrr:
    params:
        freq_band = lambda wildcards: wildcards.freq,
        chain = "{chaini}"
    output:
        "../../../../model_output/n68_rest_plv_{freq}_chain{chaini}.pkl"
    script:
        "./conn_brrr.py"