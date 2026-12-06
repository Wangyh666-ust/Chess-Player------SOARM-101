"""Compatibility entry point for manipulation.controller.pick_and_place."""
import sys

if __name__ == "__main__":
    import runpy
    # Use the original module entry point, including its CLI error handling.
    runpy.run_module("manipulation.controller.pick_and_place", run_name="__main__", alter_sys=True)
else:
    from manipulation.controller import pick_and_place as implementation
    sys.modules[__name__] = implementation
