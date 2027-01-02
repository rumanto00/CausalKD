"""Fig. 4 (v35): CESNET label-source test under the uncapped (linear) queue cost.
Values copied from causalkd_cesnet_logmodel_capfix_20261224/logs (log model without the leftover cost cap): test/ci.txt (no hidden load), htest/eval_g1.txt (mild), htest/eval_g3.txt (strong).
Seeds 17-19, 60 rings; mean and 95% ring-bootstrap interval of (intervention student - log-trained student)."""
import os, json, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
L = [2.5, 3.0, 3.5]
D = {
 "Log model": {
  "None":   [(-.0075,-.0137,-.0024),(-.0226,-.0535,.0001),(-.0266,-.4204,.2672)],
  "Mild":   [(.0430,.0187,.0711),(.2433,.1061,.4071),(1.7632,.6003,3.3033)],
  "Strong": [(6.7498,2.9983,11.1182),(24.3147,11.1481,39.8687),(50.0616,22.7676,83.3695)]},
 "Association label": {
  "None":   [(-.0316,-.0569,-.0104),(-.1481,-.2680,-.0504),(-1.0608,-2.1207,-.2487)],
  "Mild":   [(.0010,-.0006,.0024),(.0110,.0062,.0165),(.0089,-.0486,.0465)],
  "Strong": [(.0020,-.0023,.0064),(.0292,.0039,.0513),(.1102,-.0532,.2499)]}}
S = {"None": ("#6B6B6B","o",-.08), "Mild": ("#0072B2","s",0), "Strong": ("#B34700","^",.08)}
plt.rcParams.update({"font.family":"serif","font.serif":["Liberation Serif","Times New Roman","DejaVu Serif"],"mathtext.fontset":"stix","font.size":8,
 "axes.titlesize":8,"axes.labelsize":8.5,"xtick.labelsize":7.5,"ytick.labelsize":7.5,"legend.fontsize":7,"pdf.fonttype":42,"axes.linewidth":.7,"savefig.dpi":300,
 "xtick.direction":"in","ytick.direction":"in","xtick.top":True,"ytick.right":True,"legend.frameon":True,"legend.fancybox":False,"legend.edgecolor":"0.3","legend.framealpha":1,
 "patch.linewidth":.6,"legend.borderpad":.3,"legend.labelspacing":.25,"legend.handlelength":2.0,"lines.linewidth":1.2,"lines.markersize":4.5})
fig, ax = plt.subplots(1, 2, figsize=(3.45, 2.35), sharey=True, layout="constrained")
for a, (t, d), p in zip(ax, D.items(), "ab"):
    a.axhline(0, color="k", lw=.6)
    for k, v in d.items():
        c, m, o = S[k]; y = [r[0] for r in v]
        a.errorbar([x+o for x in L], y, yerr=[[r[0]-r[1] for r in v],[r[2]-r[0] for r in v]], color=c, marker=m, ms=3.5, lw=1, capsize=2, label=k)
    a.set_yscale("symlog", linthresh=.01, linscale=.6); a.set_ylim(-5, 250); a.set_xlim(2.3, 3.7); a.set_xticks(L)
    a.set_yticks([-1,-.1,-.01,0,.01,.1,1,10,100]); a.set_yticklabels(["\u22121","\u22120.1","\u22120.01","0","0.01","0.1","1","10","100"]); a.minorticks_off()
    a.grid(color=".75", lw=.5, ls=":"); a.set_axisbelow(True); a.set_title("(%s) vs. %s" % (p, t[0].lower()+t[1:]), loc="left"); a.set_xlabel("Load factor")
ax[0].set_ylabel("Utility difference")
h, l = ax[0].get_legend_handles_labels()
fig.legend([x[0] for x in h], l, title="Hidden load omitted from the logs", title_fontsize=7.5, loc="outside lower center", ncols=3)
fig.savefig(os.path.join(os.environ.get("FIG_OUT", os.path.dirname(os.path.abspath(__file__))), "cesnet_label_source."+os.environ.get("FIG_EXT","pdf")))
