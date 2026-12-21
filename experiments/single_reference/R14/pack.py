"""Checksum utilities retained for the archived evaluation scripts."""
from pathlib import Path as P
import numpy as np,json,hashlib,tarfile,os
os.chdir(P(__file__).resolve().parent)
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
