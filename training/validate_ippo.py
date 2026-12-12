"""Compatibility entry point for scripts using the original IPPO validator."""

from training.validate_ppo import (
    HOLDOUT, SELECTION, breakdown, check_games, inspect_run, main, play, rank, summarize, validate,
)


if __name__ == "__main__":
    main()
