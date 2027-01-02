"""Builds run_ablation.py from the 24 Dec run_ablation.py by listed replacements only. Each must match exactly once."""
OLD="/home/rumanto/simulator/orchestration/causalkd_congestion_loss_cesnet_s16rerun_20261224/"; import os
N=os.path.dirname(os.path.abspath(__file__)); s=open(OLD+"run_ablation.py").read()
E=[('HERE = "'+OLD.rstrip("/")+'"','HERE = "%s"'%N),
('args = ap.parse_args()','ap.add_argument("--group", default="test"); ap.add_argument("--ringseed", type=int, default=5679); ap.add_argument("--initseed", type=int, default=20261223)\nargs = ap.parse_args()'),
('OUTJ = os.path.abspath("%s/ablation_s%d.json" % (args.out, SEED))','OUTJ = os.path.abspath("%s/ablation_%s_s%d.json" % (args.out, args.group, SEED))'),
('CKPT = "%s/nets/s%d.pt" % (STAGE, SEED)','CKPT = "%s/nets/s%d.pt" % (STAGE if SEED == 14 else HERE, SEED)'),
('assert CKPT_SHA == FROZEN_SHA[SEED]','assert SEED not in FROZEN_SHA or CKPT_SHA == FROZEN_SHA[SEED]'),
('torch.manual_seed(20261223) ','torch.manual_seed(args.initseed) '),
('rng_s = np.random.default_rng(20261223)','rng_s = np.random.default_rng(args.initseed)'),
('ARMS_SPEC = [("baseline_kd", 1.0, 0.0, 0.0), ("cong_flow_only", 1.0, 1.0, 0.0),\n             ("cong_queue_only", 0.0, 0.0, 1.0), ("cong_full", 1.0, 1.0, 1.0)]','ARMS_SPEC = [("baseline_kd", 1.0, 0.0, 0.0), ("cong_full", 1.0, 1.0, 1.0)]'),
('"%s/students_s%d.pt" % (args.out, SEED)','"%s/students_%s_s%d.pt" % (args.out, args.group, SEED)'),
('B = rings(G["test"], 60, np.random.default_rng(5679))','B = rings(G[args.group], 60, np.random.default_rng(args.ringseed))'),
('if SCL == 1.0:\n    for arm, per in LOCKED_ANCHOR','if SCL == 1.0 and SEED in LOCKED_ANCHOR and args.group == "test":\n    for arm, per in LOCKED_ANCHOR'),
('res_meta = dict(seed=SEED,','res_meta = dict(group=args.group, ringseed=args.ringseed, initseed=args.initseed, seed=SEED,')]
for a,b in E:
    assert s.count(a)==1,(s.count(a),a); s=s.replace(a,b)
open(N+"/run_ablation.py","w").write(s); print("derived with",len(E),"replacements")
