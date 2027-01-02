"""rt.py on the CPU back end of Mitsuba (the machine has a GPU, which Sionna RT would otherwise try first); closes the channel files at the end"""
import sys,os,runpy,mitsuba as mi
mi.set_variant("llvm_ad_mono_polarized"); f=os.path.join(os.path.dirname(os.path.abspath(__file__)),"../kode/CausalKD_kode_uji/label_dan_latih/rt.py"); n=runpy.run_path(f,run_name="__main__")
for h in n["F"]+n["H"]: h.close()
d=sys.argv[2]+"/Output/Ns3/Channel/"; L={len(open(d+x).readlines()) for x in os.listdir(d)}; assert L=={8*int(sys.argv[5])},L
