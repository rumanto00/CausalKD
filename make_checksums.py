"""Rewrites SHA256SUMS for every file under version control.   python make_checksums.py"""
import hashlib,subprocess
F=sorted(f for f in subprocess.check_output(["git","ls-files","-z"],text=True).split("\0") if f and f!="SHA256SUMS")
open("SHA256SUMS","w").write("".join(hashlib.sha256(open(f,"rb").read()).hexdigest()+"  "+f+"\n" for f in F)); print(len(F),"files")
