"""Compatibility entry point for manipulation.controller.b5_wrist_review."""
import sys

if __name__ == "__main__":
    import runpy
    # Use the original module entry point, including its CLI error handling.
    runpy.run_module("manipulation.controller.b5_wrist_review", run_name="__main__", alter_sys=True)
else:
    from manipulation.controller import b5_wrist_review as implementation
    sys.modules[__name__] = implementation
