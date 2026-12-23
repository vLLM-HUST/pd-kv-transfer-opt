"""Additional public data reanalysis for Jun (2026), CC BY 4.0.
Run after public_tcp.py. Use --download to retrieve the extra ~0.78 GB.
"""
from pathlib import Path
import sys
import public_tcp as p
files={
    'B.tar.gz':(87726049,'19117ee60e781ffe928b3796f2ec0f2bfac216c7a647a3538208e149240e9911'),
    'D.tar.gz':(68001543,'b5d02fac5d790f100da390764c7f0f7897f45c7c6f9c57c7149e724909ddf235'),
    'E1.tar.gz':(129624619,'a165cb5e7e567b1866e4d75f67f9769d1fff3cca29e035b73e6b160920b64b3b'),
    'E2.tar.gz':(89001667,'6ea4e584b30e9089e8cd61da4b18a532252fa58b9755bb8f5e2b5fbf0b3dc413'),
    'E3.tar.gz':(36047227,'918eb33f8a4b5a77dbcd3637a871541d564d1147511596b70c5b43b3e7533b40'),
    'E4.tar.gz':(20255240,'ca569afd896609cf24673007c462baf8d56ef2dd7335c80d9d01ea1b7c82495c'),
    'E5.tar.gz':(315760164,'da1d7fd5bd9ce447314bd2f53fd647242d790f3a8d7ecea4534d5e7474cc18fb'),
    'E6.tar.gz':(10131403,'60f75a4366ce072bb65ce77b8edd492c9f9a4dd3bf21c9ccb3604a86b043706d'),
}
if __name__=='__main__':
    root,out=map(Path,sys.argv[1:3])
    p.verify_files(root,out,'--download' in sys.argv,files,'_early')
    p.get(root,out,[k.split('.')[0] for k in files],'_early')
