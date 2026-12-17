# Choosing how an LLM solves math problems under a token budget

EE 608 Applied Modeling and Optimization, course project.

Karthik Mudenahalli Ashoka, Titir Talukder, Ram Kasuru

## What this is

We have three ways to make an LLM solve a math problem (single, vote, targeted), and each one uses a different number of tokens. Problems are not equally hard, so we asked: if we only have an average budget of B tokens per problem, which method should each difficulty level get?

We ran all three methods on 128 problems from Omni-MATH (difficulty 4 and below), then wrote the choice as a linear program and solved it two ways: with CVXPY and with a dual subgradient method we coded ourselves.

## Folders

- `experiment/` the code that runs the models. `ari.py` is the original code, `ari_long.py` is the same file with higher token limits (the originals cut the answers off). `easy.jsonl` is the problem set we used.
- `results/` the raw output of the run (384 runs = 128 problems x 3 methods), the run log and a summary.
- `optimization/` the linear program, both solvers, the plots and the 70/30 test.

## How the experiment was run

Models were served with Ollama on one RTX PRO 4500 GPU: qwen3.5:27b (large, token weight 7) and qwen3.5:4b (small, token weight 1). Token budget 25200.

```
python3 experiment/ari_long.py --dataset experiment/easy.jsonl --split test --limit 128 --budget 25200 --arms single vote targeted --output runs/run-128
```

## Running the optimization part

```
pip install -r requirements.txt
cd optimization
python3 optimize.py
```

It reads `results/results.jsonl` and writes the three figures.

## Results

| | Single | Vote | Targeted |
|---|---|---|---|
| Accuracy (128 problems) | 20.3% | 10.2% | 25.8% |

At an average budget of 2,500 weighted tokens per problem the optimal allocation reaches 21.5% accuracy. Always running single gets 20.3% at about 10,700 tokens.

## Limitations

- Only 128 problems, so small differences may be noise.
- Some runs got stuck repeating themselves and were stopped. These count as wrong, and their token use was not logged, so the costs leave them out. If each stuck run is charged the full 25,200, the optimum at 2,500 drops to 19.7%.
- Difficulty comes from the dataset label, a real system would have to predict it.

## ARI provenance and references

This is a three-person EE 608 course project. The experiment runner builds on
Ram Kasuru's earlier [ARI experiment design](https://github.com/Ramkasuru/ari-omnimath/commit/74ddef9a162f51e3d1f7fc53e617e5fc5d405941),
recorded on November 26, 2026. The packaged ARI runner and
`experiment/ari.py` have identical Python syntax trees. The course repository
also includes a higher-token-cap runner and a separate difficulty-based
allocation analysis. The group author list above credits the course project.

The original Jarvis/Colab ARI experiment compares `targeted`, `random_target`,
and `whole_review` on 128 test problems. The course run reported here instead
compares `single`, `vote`, and `targeted` on a difficulty-filtered subset at a
different budget. Its results belong to the course configuration in
[`results/manifest.json`](results/manifest.json).

### Previous work and research inspiration

ARI grew out of Kasuru Kodanda Rama Raju's M.S. thesis at Stevens Institute of
Technology. The thesis compared individual fine-tuned small language models
and voting ensembles on scientific explanations. It examined factual coverage,
output format compliance, and inference latency. ARI carries that question
into competition mathematics by comparing independent voting with a supervisor
that directs smaller models to check specific parts of a draft. The EE 608
project uses measurements from three strategies to ask how an average token
budget should be allocated across difficulty groups.

### References

- Kasuru Kodanda Rama Raju (2026), *Efficient Domain Adaptation of Small Language Models Using Fine-Tuning and Ensemble Voting*, M.S. thesis, Stevens Institute of Technology, May 2026. [Thesis code and evaluation materials](https://github.com/Ramkasuru/slm-thesis).
- Belcak et al. (2025), [Small Language Models are the Future of Agentic AI](https://arxiv.org/abs/2506.02153), related work on assigning specialized roles to small models.
- Gao et al., [Omni-MATH: A Universal Olympiad Level Mathematic Benchmark for Large Language Models](https://arxiv.org/abs/2410.07985).
- Chen, Zaharia, and Zou, [FrugalGPT: How to Use Large Language Models While Reducing Cost and Improving Performance](https://arxiv.org/abs/2305.05176), related work on cost-aware model routing.
