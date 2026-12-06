"""Compatibility launcher for the square-transfer replay."""
if __name__ == "__main__":
    import runpy
    runpy.run_module("manipulation.controller.tests.replay_square_transfer", run_name="__main__", alter_sys=True)
