"""Existing SPORC x86 compiler, verified by the user on 2026-12-20."""
import importlib.util
from pathlib import Path

_spec=importlib.util.spec_from_file_location('_a100_compiler_checks',Path(__file__).with_name('part_ev_relational_compiler_toolchain.py'))
_checks=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(_checks)
POLICY=dict(_checks.POLICY,version='relational_sporc_spack_gcc_13_2_v1',
    prefix='/.autofs/tools/spack/opt/spack/linux-rhel9-skylake_avx512/gcc-11.4.1/gcc-13.2.0-ujqlkatfrjuwgq7wieom4p3bmn5w4atv',
    target='x86_64-pc-linux-gnu',
    cc_sha256='81bdcf35e39c2ecfe386f9eb99c3264bc529cfa0d608ce842b80f58835467e44',
    cxx_sha256='f70dec85edac4f2456e1b319ee5b564f5bc66be194375391755a7778e54e748b')
ToolchainError=_checks.ToolchainError

def paths():return _checks.paths(POLICY)
def environment(original):return _checks.environment(original,POLICY)
def probe(env):return _checks.probe(env,POLICY)
