"""SleepSafe - infant sleep-position + airway-visibility models (shared team library).

Everything that does NOT need PyTorch (data parsing, grouping/splitting, cropping,
augmentation, metrics, alert logic) lives in torch-free modules so it can be unit-tested
anywhere. PyTorch is imported only in model.py / train.py / export.py.
"""
__version__ = "1.0.0"
