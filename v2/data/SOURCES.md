# Data sources

No external dataset is used. All request traces are synthetic and are regenerated
deterministically by `code/llmsim/workload.py` from the seeds in `code/llmsim/config.py`:

- Arrivals: Poisson process (exponential inter-arrival gaps), rate swept by the experiments.
- Prompt lengths: lognormal, median 256 tokens, sigma 1.0, clipped to [4, 3072].
- Output lengths: lognormal, median 128 tokens, sigma 1.0, clipped to [1, 1024].
- Stress scenarios (long-prompt mix, long outputs, long context, invalid prompts, longer traces)
  are parameter changes listed in `code/llmsim/experiments.py`.

These distributions are assumptions chosen to resemble interactive chat traffic. They were not
fitted to any public or production trace. No retrieval date, license, or checksum applies.
