"""Immutable upstream identities for the public measurement audit; not dataset admission."""
import hashlib
import json
from pathlib import Path
from part_ev_fullscale.protocol import digest

ARTIFACTS = json.loads(r'''[
  {
    "local": "jetclass/run.sh",
    "url": "https://raw.githubusercontent.com/jet-universe/jetclass_generation/ae722ea560efa01c6ed814c72d15b7cdafdf3449/run.sh",
    "commit": "ae722ea560efa01c6ed814c72d15b7cdafdf3449",
    "publisher": "jet-universe/jetclass_generation",
    "path": "run.sh",
    "sha256": "a4732dd67f3dde7de96771a18197f807e5d93d933ccd21ac03074e55c5324515"
  },
  {
    "local": "jetclass/makeNtuples.C",
    "url": "https://raw.githubusercontent.com/jet-universe/jetclass_generation/ae722ea560efa01c6ed814c72d15b7cdafdf3449/makeNtuples.C",
    "commit": "ae722ea560efa01c6ed814c72d15b7cdafdf3449",
    "publisher": "jet-universe/jetclass_generation",
    "path": "makeNtuples.C",
    "sha256": "3f76a84cfdbdcef3452e718fab3d1e7d71dfa337ce1e5284b1527eb51956b42d"
  },
  {
    "local": "jetclass/delphes_card.tcl",
    "url": "https://raw.githubusercontent.com/jet-universe/jetclass_generation/ae722ea560efa01c6ed814c72d15b7cdafdf3449/delphes_card.tcl",
    "commit": "ae722ea560efa01c6ed814c72d15b7cdafdf3449",
    "publisher": "jet-universe/jetclass_generation",
    "path": "delphes_card.tcl",
    "sha256": "bf205dd95fe9fe0031847d76edf70a6a8e125ed65141ea9c479aef453588ed1c"
  },
  {
    "local": "jetclass/postprocessing/rename.py",
    "url": "https://raw.githubusercontent.com/jet-universe/jetclass_generation/ae722ea560efa01c6ed814c72d15b7cdafdf3449/postprocessing/rename.py",
    "commit": "ae722ea560efa01c6ed814c72d15b7cdafdf3449",
    "publisher": "jet-universe/jetclass_generation",
    "path": "postprocessing/rename.py",
    "sha256": "850263fccc327c784a12ca8fc922552241ecdb2ebcda16cc5fe7ad96eef05d01"
  },
  {
    "local": "jetclass/postprocessing/mergeTrees.C",
    "url": "https://raw.githubusercontent.com/jet-universe/jetclass_generation/ae722ea560efa01c6ed814c72d15b7cdafdf3449/postprocessing/mergeTrees.C",
    "commit": "ae722ea560efa01c6ed814c72d15b7cdafdf3449",
    "publisher": "jet-universe/jetclass_generation",
    "path": "postprocessing/mergeTrees.C",
    "sha256": "be2f8e95216e6dd11c5881cc3ae656e959e3ccf5662d5b5c138c5ea3a8af1b23"
  },
  {
    "local": "jetclass/LICENSE",
    "url": "https://raw.githubusercontent.com/jet-universe/jetclass_generation/ae722ea560efa01c6ed814c72d15b7cdafdf3449/LICENSE",
    "commit": "ae722ea560efa01c6ed814c72d15b7cdafdf3449",
    "publisher": "jet-universe/jetclass_generation",
    "path": "LICENSE",
    "sha256": "7f141c2dccc85aad53434bbad512e3bfef514646271819560fd837368c4c076e"
  },
  {
    "local": "delphes_pre09/modules/ParticlePropagator.cc",
    "url": "https://raw.githubusercontent.com/delphes/delphes/601a13b27b9ce32368d543adb03eaa107208d61f/modules/ParticlePropagator.cc",
    "commit": "601a13b27b9ce32368d543adb03eaa107208d61f",
    "publisher": "delphes/delphes",
    "path": "modules/ParticlePropagator.cc",
    "sha256": "ad5d6c7ae6e5e35bd7ee44c636ca171fb51bd471d8ea1e4e8729dd04eb369330"
  },
  {
    "local": "delphes_pre12/modules/ParticlePropagator.cc",
    "url": "https://raw.githubusercontent.com/delphes/delphes/7dac4ea78283e43962da51483c5be837b8d8cd3b/modules/ParticlePropagator.cc",
    "commit": "7dac4ea78283e43962da51483c5be837b8d8cd3b",
    "publisher": "delphes/delphes",
    "path": "modules/ParticlePropagator.cc",
    "sha256": "814841469f5c84de97c1860e4211802b9dfbe9fc798c64e5a6afd045e0c33452"
  },
  {
    "local": "delphes_pre12/modules/TrackSmearing.cc",
    "url": "https://raw.githubusercontent.com/delphes/delphes/7dac4ea78283e43962da51483c5be837b8d8cd3b/modules/TrackSmearing.cc",
    "commit": "7dac4ea78283e43962da51483c5be837b8d8cd3b",
    "publisher": "delphes/delphes",
    "path": "modules/TrackSmearing.cc",
    "sha256": "6ff7b1ba4cca2497347f1c0efc87155b4905749618d913c937174b9db7753f3f"
  },
  {
    "local": "delphes_pre12/external/ExRootAnalysis/ExRootConfReader.cc",
    "url": "https://raw.githubusercontent.com/delphes/delphes/7dac4ea78283e43962da51483c5be837b8d8cd3b/external/ExRootAnalysis/ExRootConfReader.cc",
    "commit": "7dac4ea78283e43962da51483c5be837b8d8cd3b",
    "publisher": "delphes/delphes",
    "path": "external/ExRootAnalysis/ExRootConfReader.cc",
    "sha256": "839f3d82cad7c809c245e2d42765324faa133302ae80336242413a508992fa8c"
  },
  {
    "local": "delphes_pre12/COPYING",
    "url": "https://raw.githubusercontent.com/delphes/delphes/7dac4ea78283e43962da51483c5be837b8d8cd3b/COPYING",
    "commit": "7dac4ea78283e43962da51483c5be837b8d8cd3b",
    "publisher": "delphes/delphes",
    "path": "COPYING",
    "sha256": "8ceb4b9ee5adedde47b31e975c1d90c73ad27b6b165a1dcd80c7c545eb65b903"
  },
  {
    "local": "delphes_pre12/modules/TreeWriter.cc",
    "url": "https://raw.githubusercontent.com/delphes/delphes/7dac4ea78283e43962da51483c5be837b8d8cd3b/modules/TreeWriter.cc",
    "commit": "7dac4ea78283e43962da51483c5be837b8d8cd3b",
    "publisher": "delphes/delphes",
    "path": "modules/TreeWriter.cc",
    "sha256": "671802b71ab47cb30f0e6479ee8312d84e0db11437f747bd0630adadfa42c047"
  },
  {
    "local": "delphes_pre12/modules/SimpleCalorimeter.cc",
    "url": "https://raw.githubusercontent.com/delphes/delphes/7dac4ea78283e43962da51483c5be837b8d8cd3b/modules/SimpleCalorimeter.cc",
    "commit": "7dac4ea78283e43962da51483c5be837b8d8cd3b",
    "publisher": "delphes/delphes",
    "path": "modules/SimpleCalorimeter.cc",
    "sha256": "04ffc2b5abe988fe1e1d0f126f3fbc505a5089aebaa69b566cd60773859f5d71"
  }
]''')
CONTRACT_SHA256 = digest(ARTIFACTS)


def verify_sources(root=None):
    root=Path(root) if root is not None else Path(__file__).resolve().parent/'public_sources'
    if root.is_symlink():raise ValueError('Public-source root must not be a symlink')
    root=root.resolve(strict=True)
    records=[]
    for row in ARTIFACTS:
        path=root/row['local']
        if not path.resolve().is_relative_to(root) or any(p.is_symlink() for p in (path,*path.parents) if p!=root.parent):
            raise ValueError('Public-source symlink/escape')
        raw=path.read_bytes().replace(b'\r\n',b'\n')
        observed=hashlib.sha256(raw).hexdigest()
        if observed!=row['sha256']:raise ValueError('Pinned public source changed: '+row['local'])
        records.append(dict(row,observed_sha256=observed,bytes=len(raw)))
    return dict(passed=True,contract_sha256=CONTRACT_SHA256,files=records,
                normalization='UTF8 bytes; CRLF normalized to upstream LF',
                scope='Source integrity only, NOT proof of dataset producer identity')
