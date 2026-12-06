"""Compatibility entry point for gameplay.chess_game."""
import sys

if __name__ == "__main__":
    import runpy
    # Use the original module entry point, including its CLI error handling.
    runpy.run_module("gameplay.chess_game", run_name="__main__", alter_sys=True)
else:
    from gameplay import chess_game as implementation
    sys.modules[__name__] = implementation
