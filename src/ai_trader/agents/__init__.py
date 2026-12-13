"""Agents (plan §9): the PPO agent, its model bundle and its behavior checks.

Agents never import MetaTrader5. Only ``agents.ppo`` imports PyTorch / Stable-Baselines3
(the ``rl`` extra); everything else here works without them.
"""
