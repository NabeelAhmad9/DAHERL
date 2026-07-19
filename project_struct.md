## Repository Structure

DAHERL/
├── ablations/
│   ├── __init__.py
│   ├── base_ablation.py
│   ├── best_expert.py
│   ├── full_daherl.py
│   ├── no_diversity.py
│   ├── no_diversity_no_expert_diversity.py
│   ├── no_expert_diversity.py
│   ├── no_regime.py
│   ├── random_allocator.py
│   └── runtime.py
├── allocator/
│   ├── allocator_agent.py
│   ├── allocator_env.py
│   ├── allocator_evaluation_notebook.ipynb
│   ├── diversity_manager.py
│   └── train_allocator.py
├── checkpoints/
├── configs/
│   ├── ablation.yaml
│   ├── allocator.yaml
│   ├── crypto-experts.yaml
│   ├── data.yaml
│   ├── experts.yaml
│   └── forex-experts.yaml
├── DAHERL-Paper/
│   ├── DAHERL.tex
│   ├── DAHERL.pdf
│   └── Figures/
├── data/
│   ├── processed/
│   │   ├── BTCUSDT/
│   │   ├── ETHUSDT/
│   │   ├── EURUSD/
│   │   └── USDJPY/
│   └── raw/
├── diversity/
│   ├── __init__.py
│   ├── diversity_manager.py
│   ├── diversity_scheduler.py
│   ├── diversity_wrapper.py
│   ├── measure_diversity.ipynb
│   ├── metrics.py
│   ├── storage.py
│   └── tests/
├── environment/
│   ├── __init__.py
│   ├── reward_functions.py
│   └── trading_env.py
├── eval_notebooks/
│   ├── ddqn.ipynb
│   ├── ppg.ipynb
│   ├── ppo.ipynb
│   ├── sac.ipynb
│   ├── td3.ipynb
│   └── tqc.ipynb
├── experiments/
│   ├── __init__.py
│   ├── compare_ablations.py
│   └── run_ablation.py
├── experts/
│   ├── __init__.py
│   ├── base_agent.py
│   ├── ddqn_expert.py
│   ├── eval_agents.ipynb
│   ├── networks.py
│   ├── ppg_expert.py
│   ├── ppo_expert.py
│   ├── sac_expert.py
│   ├── td3_expert.py
│   ├── tqc_expert.py
│   └── train_experts.py
├── preprocessing/
│   ├── __init__.py
│   ├── dataset_builder.py
│   └── feature_engineering.py
├── regime/
│   ├── __init__.py
│   ├── config.py
│   ├── dataset.py
│   ├── evaluate_regime.ipynb
│   ├── inference.py
│   ├── tcn_model.py
│   ├── train.py
│   └── train_WV.py
├── scripts/
│   ├── generate_trajectory_pkl.py
│   ├── train_no_diversity_parallel.py
│   └── trainsingleasset.py
└── README