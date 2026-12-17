"""Pinned existing native compiler for the non-admitting solver diagnostic.

No installs, module operations, PATH/LD_LIBRARY_PATH edits or CUDA imports.
Compiler processes use the same Python-worker environment except CC/CXX.
"""
import hashlib
import os
from pathlib import Path
import re
import subprocess
import time


POLICY=dict(version='relational_native_spack_gcc_13_2_v1',
    prefix='/.autofs/tools/spack/opt/spack/linux-rhel9-neoverse_v2/gcc-11.4.1/gcc-13.2.0-fj4gaqbnf3r5wb3obg44xdiwztm6mxeg',
    compiler_version='13.2.0',target='aarch64-unknown-linux-gnu',
    cc_sha256='f0ce051e379ff9b37be51f4e6716494034a5f18e736399cf9e7de05eeb082748',
    cxx_sha256='aa1eff38c8fd56b969184f25f05834c7fe9e5df98d5df2c39f2ad90f68c51b01',
    selection='absolute_existing_Spack_CC_CXX_only_no_module_or_package_changes',
    process_timeout_seconds=10,authorizes_training=False)


class ToolchainError(RuntimeError):
    def __init__(self,message,report):
        super().__init__(message);self.report=report


def paths(policy=None):
    policy=POLICY if policy is None else policy
    prefix=policy['prefix'].rstrip('/')
    return dict(CC=prefix+'/bin/gcc',CXX=prefix+'/bin/g++')


def environment(original,policy=None):
    result=dict(original);result.update(paths(policy));return result


def signature(info):return info.st_size,info.st_mtime_ns,info.st_ctime_ns


def fingerprint(path,prefix,expected):
    path=Path(path);resolved=path.resolve(strict=True);prefix=Path(prefix).resolve(strict=True)
    if not resolved.is_relative_to(prefix) or 'blindfold' in resolved.parts:
        raise ValueError('Compiler must resolve inside the pinned Spack installation')
    if not path.is_file() or not os.access(path,os.X_OK):raise ValueError('Existing executable compiler required: '+str(path))
    before=path.stat();digest=hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda:handle.read(2**20),b''):digest.update(block)
    if signature(before)!=signature(path.stat()):raise ValueError('Compiler binary changed while hashing')
    actual=digest.hexdigest()
    if not re.fullmatch('[0-9a-f]{64}',expected) or actual!=expected:
        raise ValueError('Pinned compiler binary checksum mismatch: '+str(path))
    return dict(path=str(path),resolved=str(resolved),sha256=actual,bytes=before.st_size)


def probe(env,policy=None):
    """Check actual identities/version/target; retain both output streams on error."""
    policy=POLICY if policy is None else policy;begin=time.monotonic()
    row=dict(policy=policy,passed=False,compilers={},commands=[],phase='selection',
        scope='host_compiler_identity_only_CUDA_codegen_still_required',authorizes_training=False)
    try:
        selected=paths(policy)
        if any(env.get(key)!=value for key,value in selected.items()):
            raise ValueError('Worker CC/CXX do not match the pinned native compiler')
        for key,expected in (('CC',policy['cc_sha256']),('CXX',policy['cxx_sha256'])):
            row['phase']=key+'.fingerprint'
            row['compilers'][key]=fingerprint(selected[key],policy['prefix'],expected)
            for flag in ('--version','-dumpmachine'):
                row['phase']=key+'.'+flag
                argv=[selected[key],flag]
                result=subprocess.run(argv,env=env,capture_output=True,text=True,
                    timeout=policy['process_timeout_seconds'],check=False)
                item=dict(argv=argv,returncode=result.returncode,stdout=result.stdout[-8192:],stderr=result.stderr[-8192:])
                row['commands'].append(item)
                if result.returncode:
                    raise ValueError('Compiler reporting command failed: '+str(argv)+'\n'+item['stdout']+'\n'+item['stderr'])
                if flag=='--version':
                    line=result.stdout.splitlines()[0] if result.stdout.splitlines() else ''
                    if not re.search(r'(?<![\d.])'+re.escape(policy['compiler_version'])+r'(?![\d.])',line):
                        raise ValueError('Compiler version differs from the declared toolchain')
                    row['compilers'][key]['version_line']=line
                else:
                    target=result.stdout.strip()
                    if target!=policy['target']:raise ValueError('Compiler target is not the pinned native ARM target')
                    row['compilers'][key]['target']=target
            # No update/replacement during the reporting commands is accepted.
            if fingerprint(selected[key],policy['prefix'],expected)['sha256']!=expected:
                raise ValueError('Compiler changed during qualification')
        row.update(passed=True,phase='complete',seconds=time.monotonic()-begin)
        return row
    except Exception as error:
        row.update(error=type(error).__name__+': '+str(error),seconds=time.monotonic()-begin)
        if isinstance(error,subprocess.TimeoutExpired):
            def text(value):return value.decode(errors='replace') if isinstance(value,bytes) else value or ''
            row['timeout']=dict(argv=error.cmd,seconds=error.timeout,
                stdout=text(error.stdout)[-8192:],stderr=text(error.stderr)[-8192:])
        raise ToolchainError('Native compiler qualification failed at '+row['phase']+': '+str(error),row) from error
