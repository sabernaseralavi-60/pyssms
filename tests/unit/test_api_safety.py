import importlib

import trajflow.safety as safety

MODULES = ("timetime ssm1d severity contact margins stories disturbance escape hierarchy "
           "process scenario bank calibration").split()


def test_safety_reexports_are_the_same_objects():
    names = set()
    for m in MODULES:
        mod = importlib.import_module(f"trajflow.{m}")
        for n in mod.__all__:
            assert getattr(safety, n) is getattr(mod, n)
            names.add(n)
    assert names == set(safety.__all__)
