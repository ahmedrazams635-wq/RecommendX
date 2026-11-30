#!/usr/bin/env python3
"""Convenience entry point for the full RecommendX training pipeline.

Loads movies/ratings, splits per-user into train/test, fits the
collaborative-filtering and content-based models, grid-searches the hybrid
blend weight, evaluates all candidates, and persists the deployed hybrid
model artifact + evaluation report.

Usage:
    python train.py
"""

from src.train import main

if __name__ == "__main__":
    main()
