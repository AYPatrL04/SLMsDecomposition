# MuSiQue-Ans D0 sample (plan Section 44)

500 questions sampled (stratified by hop type, fixed seed) from the MuSiQue-Ans v1.0 dev set, made by `experiments/9-musique/analysis/make_d0.py`. `dev500.inputs.json.gz` holds what a model may see (question, 20 paragraphs, sub-question texts of the gold decomposition). `dev500.references.json.gz` holds answers, aliases, hop answers and supporting paragraphs.

Source: H. Trivedi, N. Balasubramanian, T. Khot and A. Sabharwal, "MuSiQue: Multihop Questions via Single-hop Question Composition", TACL 2022 (https://github.com/stonybrooknlp/musique). MuSiQue is distributed under a CC BY 4.0 License (https://creativecommons.org/licenses/by/4.0/); this sample is a subset of its dev set with fields renamed and the supporting-paragraph flags moved to the references.
