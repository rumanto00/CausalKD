// CausalKD study in 5G-LENA: one gNB, U users, saturated downlink, TDMA round robin, HARQ with Chase combining.
// Modes: "run" evaluates an MCS controller; "label" records channel states and evaluates every MCS on the same channel with LENA's own decoder model.
#include "ns3/antenna-module.h"
#include "ns3/applications-module.h"
#include "ns3/core-module.h"
#include "ns3/internet-module.h"
#include "ns3/mobility-module.h"
#include "ns3/network-module.h"
#include "ns3/nr-ckd-hook.h"
#include "ns3/nr-eesm-ir-t2.h"
#include "ns3/nr-module.h"
#include "ns3/point-to-point-module.h"
#include "ns3/traces-channel-model.h"
#include "ns3/traces-spectrum-propagation-loss-model.h"

#include <fstream>
#include <map>

using namespace ns3;

struct Net // small MLP: ReLU hidden layers, linear output
{
    std::vector<std::vector<std::vector<float>>> W;
    std::vector<std::vector<float>> b;

    void Load(const std::string& f)
    {
        std::ifstream s(f);
        NS_ABORT_MSG_IF(!s, "no weights " << f);
        int L;
        s >> L;
        for (int l = 0; l < L; l++)
        {
            int r, c;
            s >> r >> c;
            W.emplace_back(r, std::vector<float>(c));
            b.emplace_back(r);
            for (auto& x : W.back())
                for (auto& y : x)
                    s >> y;
            for (auto& y : b.back())
                s >> y;
        }
    }

    std::vector<float> operator()(std::vector<float> x) const
    {
        for (size_t l = 0; l < W.size(); l++)
        {
            std::vector<float> y(b[l]);
            for (size_t i = 0; i < y.size(); i++)
            {
                for (size_t j = 0; j < x.size(); j++)
                    y[i] += W[l][i][j] * x[j];
                if (l + 1 < W.size())
                    y[i] = std::max(y[i], 0.f);
            }
            x = y;
        }
        return x;
    }
};

struct User
{
    int ue{-1};
    bool ctl{false};
    int64_t tLast{-1};
    int n{0};
    double r1{0}, r2{0}, corr{0}, mean{0}, var{4}, dif{2}, off{0};
    int lastCqi{0};
    std::map<int, double> rep; // harqId -> report used for the decision
    std::map<int, std::array<uint32_t, 4>> proc; // harqId -> mcs, symbols, bytes, last NACKed rv + 1
    double bytes{0}, sym{0}, retxSym{0}, first{0}, firstErr{0}, lost{0};
    std::vector<std::pair<int64_t, SpectrumValue>> tr;
    std::vector<std::pair<int64_t, int>> cq;
};

int
main(int argc, char** argv)
{
    uint32_t U = 16, seed = 1;
    double speed = 30, radius = 200, power = 30, simT = 2.4, warm = 0.6, target = .1, price = 1, freq = 3.5e9, bw = 20e6;
    std::string mode = "run", ctl = "olla", other = "olla", out = "out.txt", net = "", scen = "UMi";
    uint32_t rtt = 8, share = 2, every = 6, ant = 1;
    CommandLine cmd(__FILE__);
    cmd.AddValue("U", "", U);
    cmd.AddValue("seed", "", seed);
    cmd.AddValue("speed", "km/h", speed);
    cmd.AddValue("radius", "", radius);
    cmd.AddValue("power", "dBm", power);
    cmd.AddValue("simT", "", simT);
    cmd.AddValue("warm", "", warm);
    cmd.AddValue("target", "OLLA BLER target of the controlled users", target);
    cmd.AddValue("price", "slot price relative to the measured cell throughput per symbol", price);
    cmd.AddValue("mode", "", mode);
    cmd.AddValue("ctl", "lena|olla|net|bler", ctl);
    cmd.AddValue("other", "", other);
    cmd.AddValue("out", "", out);
    cmd.AddValue("net", "", net);
    cmd.AddValue("share", "every share-th user runs ctl, 1: all", share);
    cmd.AddValue("rtt", "", rtt);
    cmd.AddValue("every", "", every);
    cmd.AddValue("scen", "", scen);
    std::string traces;
    cmd.AddValue("traces", "folder/ of a ray-traced scenario", traces);
    int lo = -99, hi = 99;
    cmd.AddValue("lo", "lowest MCS allowed, relative to the ACK/NACK-corrected report (log-supported range)", lo);
    cmd.AddValue("hi", "highest MCS allowed, same reference", hi);
    double nf = 7;
    cmd.AddValue("nf", "UE noise figure plus interference margin, dB", nf);
    double app = .3;
    cmd.AddValue("app", "", app);
    bool stock = false, shadow = false;
    cmd.AddValue("shadow", "", shadow);
    std::string cond = "NLOS";
    double rmin = 30;
    cmd.AddValue("stockHarq", "keep LENA's DL HARQ allocation", stock);
    cmd.AddValue("cond", "Default|LOS|NLOS", cond);
    bool trace = false;
    cmd.AddValue("trace", "", trace);
    cmd.AddValue("rmin", "", rmin);
    double eps = 0; int range = 0; bool excl = false; double offered = 150e6;
    cmd.AddValue("eps", "share of new transmissions with a random MCS", eps);
    cmd.AddValue("range", "0: uniform over all MCS; k: uniform within k of the OLLA choice", range);
    cmd.AddValue("excl", "ACK/NACK of random trials do not move OLLA", excl);
    std::string live; cmd.AddValue("live", "file for training samples of the controlled users", live);
    cmd.AddValue("offered", "bit/s of the whole cell", offered);
    cmd.Parse(argc, argv);
    NrCkdHook::harqSameResources = !stock;
    RngSeedManager::SetSeed(7);
    RngSeedManager::SetRun(seed);

    Config::SetDefault("ns3::NrRlcUm::MaxTxBufferSize", UintegerValue(300000));
    Config::SetDefault("ns3::ThreeGppChannelModel::UpdatePeriod", TimeValue(Seconds(0)));
    Config::SetDefault("ns3::NrAmc::AmcModel", EnumValue(NrAmc::ErrorModel));
    Config::SetDefault("ns3::NrAmc::ErrorModelType", TypeIdValue(NrEesmIrT2::GetTypeId()));
    Config::SetDefault("ns3::NrMacSchedulerNs3::CqiTimerThreshold", TimeValue(Seconds(10)));

    NodeContainer gnb, ues;
    gnb.Create(1);
    ues.Create(U);
    MobilityHelper mg;
    mg.SetMobilityModel("ns3::ConstantPositionMobilityModel");
    mg.Install(gnb);
    gnb.Get(0)->GetObject<MobilityModel>()->SetPosition(Vector(0, 0, 10));
    MobilityHelper mu;
    mu.SetMobilityModel("ns3::ConstantVelocityMobilityModel");
    mu.Install(ues);
    Ptr<UniformRandomVariable> rv = CreateObject<UniformRandomVariable>();
    rv->SetStream(900);
    for (uint32_t i = 0; i < U; i++)
    {
        double r = std::sqrt(rv->GetValue(rmin * rmin, radius * radius)), a = rv->GetValue(0, 2 * M_PI), d = rv->GetValue(0, 2 * M_PI);
        auto m = ues.Get(i)->GetObject<ConstantVelocityMobilityModel>();
        m->SetPosition(Vector(r * cos(a), r * sin(a), 1.5));
        m->SetVelocity(Vector(speed / 3.6 * cos(d), speed / 3.6 * sin(d), 0));
    }

    if (!traces.empty())
    {
        std::ifstream f(traces + "ue.txt");
        f >> NrCkdHook::traceStep;
        for (uint32_t i = 0; i < U; i++)
        {
            double x, y, vx, vy;
            f >> x >> y >> vx >> vy;
            NS_ABORT_MSG_IF(!f, "too few traced users");
            auto m = ues.Get(i)->GetObject<ConstantVelocityMobilityModel>();
            m->SetPosition(Vector(x, y, 1.5));
            m->SetVelocity(Vector(vx, vy, 0));
        }
    }

    Ptr<NrPointToPointEpcHelper> epc = CreateObject<NrPointToPointEpcHelper>();
    Ptr<IdealBeamformingHelper> bf = CreateObject<IdealBeamformingHelper>();
    Ptr<NrHelper> nr = CreateObject<NrHelper>();
    Config::SetDefault("ns3::NrUeRrc::T300", TimeValue(MilliSeconds(1000)));
    Config::SetDefault("ns3::NrGnbRrc::ConnectionRequestTimeoutDuration", TimeValue(MilliSeconds(900)));
    nr->SetBeamformingHelper(bf);
    nr->SetEpcHelper(epc);
    bf->SetAttribute("BeamformingMethod", TypeIdValue(DirectPathBeamforming::GetTypeId()));
    epc->SetAttribute("S1uLinkDelay", TimeValue(MilliSeconds(0)));
    CcBwpCreator cc;
    auto band = cc.CreateOperationBandContiguousCc(CcBwpCreator::SimpleOperationBandConf(freq, bw, 1));
    Ptr<NrChannelHelper> ch = CreateObject<NrChannelHelper>();
    if (!traces.empty())
    {
        auto k = traces.find_last_of('/', traces.size() - 2);
        Ptr<TracesChannelModel> tm = CreateObject<TracesChannelModel>(traces.substr(0, k + 1), traces.substr(k + 1));
        Config::SetDefault("ns3::TracesSpectrumPropagationLossModel::ChannelModel", PointerValue(tm));
        ch->ConfigureSpectrumFactory(TracesSpectrumPropagationLossModel::GetTypeId());
        ch->AssignChannelsToBands({band}, NrChannelHelper::INIT_FADING);
    }
    else
    {
    ch->ConfigureFactories(scen, cond, "ThreeGpp");
    if (cond == "Default")
        ch->SetChannelConditionModelAttribute("UpdatePeriod", TimeValue(Seconds(0)));
    ch->SetPathlossAttribute("ShadowingEnabled", BooleanValue(shadow));
    ch->AssignChannelsToBands({band});
    }
    auto bwps = CcBwpCreator::GetAllBwps({band});
    nr->SetSchedulerTypeId(TypeId::LookupByName("ns3::NrMacSchedulerTdmaRR"));
    for (auto w : {0, 1})
    {
        auto s = [&](const std::string& k, const AttributeValue& v) { w ? nr->SetUeAntennaAttribute(k, v) : nr->SetGnbAntennaAttribute(k, v); };
        s("NumRows", UintegerValue(ant));
        s("NumColumns", UintegerValue(ant));
        s("AntennaElement", PointerValue(CreateObject<IsotropicAntennaModel>()));
    }
    nr->SetDlErrorModel("ns3::NrEesmIrT2");
    nr->SetUlErrorModel("ns3::NrEesmIrT2");
    nr->SetUePhyAttribute("NoiseFigure", DoubleValue(nf));
    auto gd = nr->InstallGnbDevice(gnb, bwps);
    auto ud = nr->InstallUeDevice(ues, bwps);
    int64_t st = 1000;
    st += nr->AssignStreams(gd, st);
    st += nr->AssignStreams(ud, st);
    nr->GetGnbPhy(gd.Get(0), 0)->SetAttribute("Numerology", UintegerValue(1));
    nr->GetGnbPhy(gd.Get(0), 0)->SetAttribute("TxPower", DoubleValue(power));

    auto [rh, rhAddr] = epc->SetupRemoteHost("100Gb/s", 2500, Seconds(0));
    InternetStackHelper().Install(ues);
    auto ip = epc->AssignUeIpv4Address(NetDeviceContainer(ud));
    nr->AttachToClosestGnb(ud, gd);
    ApplicationContainer srv, cli;
    for (uint32_t i = 0; i < U; i++)
    {
        srv.Add(UdpServerHelper(1234).Install(ues.Get(i)));
        UdpClientHelper c(ip.GetAddress(i), 1234);
        c.SetAttribute("MaxPackets", UintegerValue(0xffffffff));
        c.SetAttribute("PacketSize", UintegerValue(1400));
        c.SetAttribute("Interval", TimeValue(Seconds(1400 * 8. * U / offered)));
        cli.Add(c.Install(rh));
    }
    srv.Start(Seconds(app));
    cli.Start(Seconds(app));

    // link table: flat SINR -> CQI, TBLER for a one-symbol transport block
    Ptr<NrAmc> amc = CreateObject<NrAmc>();
    amc->SetDlMode();
    Ptr<NrEesmIrT2> em = CreateObject<NrEesmIrT2>();
    const int NM = em->GetMaxMcs() + 1;
    std::vector<double> thr(NM, 99), cqiDb(16, -10), tbs(NM);
    std::vector<int> rbs;
    Net model;
    if (!net.empty())
        model.Load(net);

    std::map<uint16_t, User> S;
    auto slot = [] { return Simulator::Now().GetMicroSeconds() / 500; };
    auto who = [&](uint16_t rnti) -> User& {
        auto& u = S[rnti];
        if (u.ue < 0)
        {
            for (uint32_t i = 0; i < U; i++)
                if (nr->GetUePhy(ud.Get(i), 0)->GetRnti() == rnti)
                    u.ue = i;
            u.ctl = u.ue % share == 0;
        }
        return u;
    };
    bool on = false;
    auto tables = [&](const SpectrumValue& ref) {
        rbs.clear();
        for (size_t i = 0; i < ref.GetValuesN(); i++)
            rbs.push_back(i);
        std::vector<std::pair<double, int>> cq;
        for (int m = 0; m < NM; m++)
            tbs[m] = amc->CalculateTbSize(m, 1, rbs.size());
        std::ofstream f(out + ".link");
        for (double x = -12; x < 40; x += .25)
        {
            SpectrumValue v(ref.GetSpectrumModel());
            v = std::pow(10, x / 10);
            uint8_t dummy;
            int c = amc->CreateCqiFeedbackSiso(v, dummy);
            cq.emplace_back(x, c);
            f << x << " " << c;
            for (int m = 0; m < NM; m++)
            {
                double e = em->GetTbDecodificationStats(v, rbs, tbs[m], m, {})->m_tbler;
                f << " " << e;
                if (e <= .1 && thr[m] > 90)
                    thr[m] = x;
            }
            f << "\n";
        }
        for (int c = 0; c < 16; c++)
        {
            double s = 0;
            int k = 0;
            for (auto& [x, q] : cq)
                if (q == c && x > -8 && x < 26)
                    s += x, k++;
            if (k)
                cqiDb[c] = s / k;
            else if (c)
                cqiDb[c] = cqiDb[c - 1] + 1;
        }
        std::ofstream g(out + ".tab");
        for (int m = 0; m < NM; m++)
            g << tbs[m] << " " << thr[m] << "\n";
        for (int c = 0; c < 16; c++)
            g << cqiDb[c] << "\n";
        on = true;
    };
    std::ofstream dbg;
    if (trace)
        dbg.open(out + ".dbg");
    NrCkdHook::sinr = [&](uint16_t rnti, const SpectrumValue& v) {
        if (false && Simulator::Now() > Seconds(.88) && Simulator::Now() < Seconds(.9))
        {
            double a = 0, lo = 1e9;
            for (size_t i = 0; i < v.GetValuesN(); i++)
                a += v[i], lo = std::min(lo, v[i]);
            uint8_t q;
            dbg << Simulator::Now().GetMicroSeconds() << " " << rnti << " " << 10 * log10(a / v.GetValuesN()) << " " << 10 * log10(lo) << " " << +amc->CreateCqiFeedbackSiso(v, q) << "\n";
        }
        if (!on)
            tables(v);
        if (trace && Simulator::Now() > Seconds(warm))
        {
            double a = 0;
            for (size_t i = 0; i < v.GetValuesN(); i++)
                a += v[i];
            dbg << slot() << " " << who(rnti).ue << " " << 10 * log10(a / v.GetValuesN()) << "\n";
        }
        if (mode == "label" && Simulator::Now() > Seconds(warm))
        {
            auto& u = who(rnti);
            if (u.tr.empty() || u.tr.back().first != slot())
                u.tr.emplace_back(slot(), v);
        }
    };
    NrCkdHook::cqi = [&](uint16_t rnti, uint8_t c) {
        if (!on)
            return;
        auto& u = who(rnti);
        double r = cqiDb[std::min<int>(c, 15)];
        if (u.n)
        {
            u.dif = .95 * u.dif + .05 * std::abs(r - u.r1);
            u.var = .98 * u.var + .02 * (r - u.mean) * (r - u.mean);
        }
        u.r2 = u.n ? u.r1 : r;
        u.r1 = r;
        u.n++;
        u.mean += (r - u.mean) / std::min(u.n, 100);
        u.tLast = slot();
        if (mode == "label" && Simulator::Now() > Seconds(warm))
            u.cq.emplace_back(slot(), c);
    };
    std::function<uint8_t(uint16_t, uint8_t, uint8_t)> base;
    double pr = 0, cb = 0, cs = 0; // slot price: delivered bytes per used symbol of the whole cell, measured online
    if (ctl != "lena" || other != "lena")
        base = [&](uint16_t rnti, uint8_t, uint8_t def) -> uint8_t {
            if (!on)
                return def;
            auto& u = who(rnti);
            if (!u.n)
                return def;
            std::string k = u.ctl ? ctl : other;
            if (k == "lena")
                return def;
            if (k == "olla")
            {
                int m = 0;
                for (int i = 0; i < NM; i++)
                    if (thr[i] <= u.r1 - u.off)
                        m = i;
                return m;
            }
            pr = price * cb / std::max(cs, 1.) / 100;
            float a = std::max<int64_t>(slot() - u.tLast, 0);
            const std::string rule = k;
            // the network gives the failure probability of each of the four attempts for every MCS
            auto y = model({float((u.r1 - 12) / 10), std::log1p(a) / 3, float((u.mean - 12) / 10), 1.f / std::sqrt(float(std::min(u.n, 100))), float(std::sqrt(u.var) / 4), float(u.dif / 3), float((u.r1 - u.r2) / 5), float(u.corr / 5)});
            int best = -1;
            double top = -1e9;
            int ref = 0;
            for (int i = 0; i < NM; i++)
                if (thr[i] <= u.r1 + u.corr)
                    ref = i;
            const int m0 = std::clamp(ref + lo, 0, NM - 1), m1 = std::clamp(ref + hi, 0, NM - 1);
            for (int m = m0; m <= m1; m++)
            {
                double q = 1, A = 1, e1 = 0;
                for (int k = 0; k < 4; k++)
                {
                    q /= 1 + std::exp(-y[4 * m + k]);
                    if (k == 0)
                        e1 = q;
                    if (k < 3)
                        A += q;
                }
                double B = tbs[m] / 100 * (1 - q);
                double v = rule == "bler" ? (m == 0 || e1 <= target ? m : -1) : rule == "own" ? B / A : B - pr * A;
                if (v > top)
                    top = v, best = m;
            }
            return std::max(best, 0);
        };
    Ptr<UniformRandomVariable> ex = CreateObject<UniformRandomVariable>();
    ex->SetStream(901);
    std::map<uint16_t, std::pair<int64_t, int>> last; // rnti -> slot of the last decision, random MCS or -1
    std::map<std::pair<uint16_t, uint8_t>, bool> rnd;  // rnti, HARQ process -> random trial
    double nD = 0, nR = 0, lossR = 0, udp0 = 0;
    NrCkdHook::select = [&](uint16_t rnti, uint8_t q, uint8_t def) -> uint8_t {
        int m = base(rnti, q, def);
        if (!on || !who(rnti).n || eps <= 0)
            return m;
        auto& l = last[rnti];
        if (l.first != slot())
        {
            l = {slot(), -1};
            if (ex->GetValue() < eps)
            {
                int a = range ? std::max(m - range, 0) : 0, b = range ? std::min(m + range, NM - 1) : NM - 1;
                l.second = std::min<int>(a + int(ex->GetValue() * (b - a + 1)), b);
            }
        }
        return l.second >= 0 ? l.second : m;
    };
    Simulator::Schedule(Seconds(warm), [&]() { for (uint32_t i = 0; i < U; i++) udp0 += srv.Get(i)->GetObject<UdpServer>()->GetReceived(); });
    std::ofstream lv;
    if (!live.empty())
        lv.open(live);
    struct Sample { std::array<float, 8> x; int m, tried; bool rnd; int ref; };
    std::map<std::pair<uint16_t, uint8_t>, Sample> open;
    std::ofstream lg;
    if (mode == "label")
        lg.open(out + ".dec");
    NrCkdHook::dci = [&](uint16_t rnti, uint8_t id, uint8_t mcs, uint8_t ns, uint32_t tb) {
        auto& u = who(rnti);
        rnd[{rnti, id}] = last.count(rnti) && last[rnti].first == slot() && last[rnti].second >= 0;
        if (Simulator::Now() > Seconds(warm))
            nD++, nR += rnd[{rnti, id}];
        u.proc[id] = {mcs, ns, tb, 0};
        if (lv.is_open() && Simulator::Now() > Seconds(warm) && u.n >= 5)
        {
            int ref = 0;
            for (int i = 0; i < NM; i++)
                if (thr[i] <= u.r1 + u.corr)
                    ref = i;
            open[{rnti, id}] = {{float((u.r1 - 12) / 10), float(std::log1p(std::max<int64_t>(slot() - u.tLast, 0)) / 3), float((u.mean - 12) / 10), float(1 / std::sqrt(std::min(u.n, 100))), float(std::sqrt(u.var) / 4), float(u.dif / 3), float((u.r1 - u.r2) / 5), float(u.corr / 5)}, mcs, 0, rnd[{rnti, id}], ref};
        }
        else
            open.erase({rnti, id});
        u.rep[id] = u.r1;
        if (mode == "label" && Simulator::Now() > Seconds(warm))
            lg << "D " << u.ue << " " << slot() << " " << +id << " " << +mcs << " " << +ns << " " << (u.r1 - 12) / 10 << " " << slot() - u.tLast << " " << (u.mean - 12) / 10 << " " << std::sqrt(u.var) / 4 << " " << u.dif / 3 << " " << (u.r1 - u.r2) / 5 << "\n";
        if (Simulator::Now() > Seconds(warm))
            u.sym += ns;
    };

    std::map<std::pair<uint16_t, uint8_t>, int64_t> t0;
    std::map<int, int> gap;
    NrCkdHook::harq = [&](uint16_t rnti, uint8_t id, uint8_t r, bool ok, bool last) {
        auto& u = who(rnti);
        auto it = u.proc.find(id);
        if (it == u.proc.end())
            return;
        auto& p = it->second;
        if (!ok && p[3] == uint32_t(r) + 1)
            return; // the same NACK, waiting for room
        bool in = Simulator::Now() > Seconds(warm);
        if (mode == "label" && in)
            lg << "H " << u.ue << " " << slot() << " " << +id << " " << +r << " " << ok << "\n";
        if (auto o = open.find({rnti, id}); lv.is_open() && o != open.end())
        {
            o->second.tried++;
            if (ok || last)
            {
                auto& a = o->second;
                for (float x : a.x)
                    lv << x << " ";
                lv << a.m << " " << a.tried << " " << ok << " " << a.rnd << " " << a.ref << " " << u.ue << "\n";
                open.erase(o);
            }
        }
        const bool isR = rnd[{rnti, id}];
        if (r == 0 && !(excl && isR))
        {
            // report correction: logistic update towards the SINR offset that explains the decoding outcomes
            double q = 1 / (1 + std::exp((u.rep[id] + u.corr - thr[p[0]]) / 1.5));
            u.corr = std::clamp(u.corr - .4 * ((ok ? 0. : 1.) - q), -10., 15.);
            double tg = u.ctl && ctl == "olla" ? target : .1;
            u.off = std::clamp(u.off + (ok ? -.1 : .1 * (1 - tg) / tg), -10., 10.);
            if (in)
                u.first += p[1], u.firstErr += ok ? 0 : p[1];
        }
        cs = cs * .9998 + p[1];
        cb = cb * .9998 + (ok ? p[2] : 0);
        if (in && ok)
            u.bytes += p[2];
        if (in && !ok && !last)
            u.sym += p[1], u.retxSym += p[1];
        if (in && !ok && last)
            u.lost += 1, lossR += isR;
        if (r > 0)
            gap[slot() - t0[{rnti, id}]]++;
        t0[{rnti, id}] = slot();
        p[3] = r + 1;
        if (ok || last)
            u.proc.erase(it);
    };

    Simulator::Stop(Seconds(simT));
    Simulator::Run();
    double mac = 0, lost = 0, sym = 0, udp = -udp0;
    for (auto& [r, u] : S)
        mac += u.bytes, lost += u.lost, sym += u.sym;
    for (uint32_t i = 0; i < U; i++)
        udp += srv.Get(i)->GetObject<UdpServer>()->GetReceived();
    std::cout << "{\"mac\":" << mac * 8 / (simT - warm) / 1e6 << ",\"udp\":" << udp * 1400 * 8 / (simT - warm) / 1e6 << ",\"blocks\":" << nD << ",\"random\":" << nR << ",\"lost\":" << lost << ",\"lostR\":" << lossR << ",\"sym\":" << sym << "}" << std::endl;
    std::ofstream f(out);
    for (auto& [r, u] : S)
        f << u.ue << " " << u.ctl << " " << u.bytes / (simT - warm) << " " << u.sym << " " << u.retxSym << " " << u.first << " " << u.firstErr << " " << u.mean << " " << u.off << " " << u.lost << " " << u.corr << "\n";
    f.close();
    std::ofstream gf(out + ".gap");
    for (auto& [a, b] : gap)
        gf << a << " " << b << "\n";
    gf.close();
    if (mode == "label")
    {
        std::ofstream g(out + ".lab");
        for (auto& [r, u] : S)
        {
            std::map<int64_t, size_t> ix;
            for (size_t i = 0; i < u.tr.size(); i++)
                ix[u.tr[i].first] = i;
            for (auto& [t, c] : u.cq)
                g << "C " << u.ue << " " << t << " " << c << "\n";
            int64_t next = 0;
            for (auto& [t, i] : ix)
            {
                if (t < next)
                    continue;
                next = t + every;
                std::vector<const SpectrumValue*> v;
                for (int k = 0; k < 4; k++)
                {
                    auto j = ix.lower_bound(t + k * rtt);
                    if (j == ix.end() || j->first > t + k * rtt + 3)
                        break;
                    v.push_back(&u.tr[j->second].second);
                }
                if (v.size() < 4)
                    continue;
                g << "L " << u.ue << " " << t;
                for (int m = 0; m < NM; m++)
                {
                    NrErrorModel::NrErrorModelHistory h;
                    for (int k = 0; k < 4; k++)
                    {
                        auto o = em->GetTbDecodificationStats(*v[k], rbs, tbs[m], m, h);
                        g << " " << float(o->m_tbler);
                        h.push_back(o);
                        if (o->m_tbler < 1e-4)
                        {
                            for (k++; k < 4; k++)
                                g << " 0";
                        }
                    }
                }
                g << "\n";
            }
        }
    }
    dbg.close();
    if (!traces.empty())
        std::_Exit(0); // SioLENA's trace model faults in the teardown; all output is written
    Simulator::Destroy();
    return 0;
}
