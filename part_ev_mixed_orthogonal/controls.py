"""Mechanism factories only; no CLI or automatic full control training."""
from .model import build_model
def damped(**kwargs):return build_model('damped',**kwargs)
def signed(**kwargs):return build_model('signed',**kwargs)
def allocation(**kwargs):return build_model('identity',**kwargs)
def reference(**kwargs):return build_model('control',**kwargs)
