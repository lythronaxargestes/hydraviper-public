# Making Teams and Influencing Agents: Efficiently Coordinating Decision Trees for Interpretable Multi-Agent Reinforcement Learning

Public code release for paper published at the 8th AAAI/ACM Conference on AI, Ethics, and Society.

The multi-agent particle world (MPE) environments are taken from
> Ryan Lowe, Yi Wu, Aviv Tamar, Jean Harb, Pieter Abbeel, and Igor Mordatch. 2017. Multi-Agent Actor-Critic for Mixed Cooperative-Competitive Environments. In *Proceedings of the 31st Conference on Neural Information Processing Systems (NeurIPS '17)*. NeurIPS, Long Beach, USA, 6379–6390. https://doi.org/10.5555/3295222.3295385

The traffic signal control (TSC) environment is modified from `sumo-rl`, which is from
> Lucas N. Alegre, Ana L.C. Bazzan, and Bruno C. da Silva. 2021. Quantifying the impact of non-stationarity in reinforcement learning-based traffic signal control. *PeerJ Computer Science* 7 (2021), e575. https://doi.org/10.7717/peerj-cs.575

The TSC simulations are taken from `RESCO`, which is from
> James Ault and Guni Sharon. 2021. Reinforcement learning benchmarks for traffic signal control. In *Proceedings of the 35th Conference on Neural Information Processing Systems, Datasets and Benchmarks Track* (NeurIPS '21). NeurIPS, Virtual, 1–11.

* To run MPE experiments, run `run_exp_mpe.sh`.
* To run TSC experiments, run `run_exp_tsc.sh`.
* To profile algorithm runtimes, run `profile.sh`.
* To plot results, run `plot_results.py`.