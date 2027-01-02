"""ckd-explore.cc -> ckd-live.cc: also write every decision as a training sample (the eight inputs the controller sees, the MCS, whether it was a random trial) and the outcome of each attempt.
python3 patch_log.py ckd-explore.cc ckd-live.cc"""
import sys
s=open(sys.argv[1]).read()
def r(a,b):
    global s; assert s.count(a)==1,(s.count(a),a[:70]); s=s.replace(a,b)
r('    cmd.AddValue("offered",','    std::string live; cmd.AddValue("live", "file for training samples of the controlled users", live);\n    cmd.AddValue("offered",')
r('    std::ofstream lg;\n','''    std::ofstream lv;
    if (!live.empty())
        lv.open(live);
    struct Sample { std::array<float, 8> x; int m, tried; bool rnd; int ref; };
    std::map<std::pair<uint16_t, uint8_t>, Sample> open;
    std::ofstream lg;
''')
r('        u.proc[id] = {mcs, ns, tb, 0};','''        u.proc[id] = {mcs, ns, tb, 0};
        if (lv.is_open() && Simulator::Now() > Seconds(warm) && u.n >= 5)
        {
            int ref = 0;
            for (int i = 0; i < NM; i++)
                if (thr[i] <= u.r1 + u.corr)
                    ref = i;
            open[{rnti, id}] = {{float((u.r1 - 12) / 10), float(std::log1p(std::max<int64_t>(slot() - u.tLast, 0)) / 3), float((u.mean - 12) / 10), float(1 / std::sqrt(std::min(u.n, 100))), float(std::sqrt(u.var) / 4), float(u.dif / 3), float((u.r1 - u.r2) / 5), float(u.corr / 5)}, mcs, 0, rnd[{rnti, id}], ref};
        }
        else
            open.erase({rnti, id});''')
r('        const bool isR = rnd[{rnti, id}];','''        if (auto o = open.find({rnti, id}); lv.is_open() && o != open.end())
        {
            o->second.tried++;
            if (ok || last)
            {
                auto& a = o->second;
                for (float x : a.x)
                    lv << x << " ";
                lv << a.m << " " << a.tried << " " << ok << " " << a.rnd << " " << a.ref << " " << u.ue << "\\n";
                open.erase(o);
            }
        }
        const bool isR = rnd[{rnti, id}];''')
open(sys.argv[2],"w").write(s)
