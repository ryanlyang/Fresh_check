"""Torch-free per-block precision inventory used by runtime and admission."""
from .config import SENSITIVE as KINDS
SENSITIVE={f'{block}.{kind}' for block in ('block7','block8') for kind in KINDS}
