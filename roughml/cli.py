"""Command-line interface: python -m roughml <command> ..."""
from __future__ import annotations

import argparse

import pandas as pd

from .data import MATERIALS, NOSE_RADII, generate, theoretical_ra
from .model import RoughnessModel, optimize


def cmd_generate(args):
    df = generate(args.n, seed=args.seed)
    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df)} synthetic turning experiments to {args.out}")


def _fmt(m):
    return (f"R2(log)={m['r2']:.3f}  MAE={m['mae_um']:.3f} um  MAPE={m['mape']:.1%}  "
            f"90%-interval coverage={m['interval_coverage']:.1%}")


def cmd_train(args):
    df = pd.read_csv(args.csv) if args.csv else generate(args.n + 1000, seed=args.seed)
    test = df.sample(frac=0.25 if args.csv else 1000 / len(df), random_state=args.seed)
    train = df.drop(test.index)
    print(f"Train: {len(train)} rows, test: {len(test)} rows"
          f" ({'from ' + args.csv if args.csv else 'synthetic'})\n")
    baseline = test.ra_um.values
    th = theoretical_ra(test.feed, test.nose_radius)
    print(f"Textbook f^2/(32r) only : MAPE={float((abs(th - baseline) / baseline).mean()):.1%}")
    pure = RoughnessModel(physics=False, seed=args.seed).fit(train)
    print(f"Pure ML                 : {_fmt(pure.evaluate(test))}")
    model = RoughnessModel(physics=True, seed=args.seed).fit(train)
    print(f"Physics-informed ML     : {_fmt(model.evaluate(test))}")
    model.save(args.out)
    print(f"\nSaved physics-informed model to {args.out}")


def _setup(args):
    return dict(nose_radius=args.nose_radius, flank_wear=args.wear,
                overhang_ratio=args.overhang, coolant=int(not args.dry), material=args.material)


def cmd_predict(args):
    model = RoughnessModel.load(args.model)
    row = pd.DataFrame([dict(cutting_speed=args.vc, feed=args.feed, depth_of_cut=args.ap,
                             **_setup(args))])
    p = model.predict(row).iloc[0]
    print(f"Theoretical Ra (f^2/32r): {theoretical_ra(args.feed, args.nose_radius):.3f} um")
    print(f"Predicted Ra            : {p.ra_pred:.3f} um  (90% prediction interval {p.ra_lo:.3f} - {p.ra_hi:.3f})")
    print(f"MRR                     : {args.vc * args.feed * args.ap:.1f} cm^3/min")


def cmd_optimize(args):
    model = RoughnessModel.load(args.model)
    s = _setup(args)
    best = optimize(model, args.ra_max, vc_range=(args.vc_min, args.vc_max),
                    ap_range=(args.ap_min, args.ap_max), coolant=bool(s.pop("coolant")), **s)
    if best.empty:
        print(f"No settings keep the upper Ra bound under {args.ra_max} um. "
              "Try a larger nose radius, a fresh insert, or a stiffer setup.")
        return
    cols = ["cutting_speed", "feed", "depth_of_cut", "ra_pred", "ra_hi", "mrr_cm3_min"]
    print(f"Highest-MRR settings with upper Ra bound <= {args.ra_max} um:\n")
    print(best[cols].round(3).to_string(index=False))


def _add_setup(p):
    p.add_argument("--material", default="steel_1045", choices=list(MATERIALS))
    p.add_argument("--nose-radius", type=float, default=0.8, help=f"mm, e.g. {NOSE_RADII}")
    p.add_argument("--wear", type=float, default=0.1, help="flank wear VB (mm)")
    p.add_argument("--overhang", type=float, default=3.0, help="tool overhang L/D")
    p.add_argument("--dry", action="store_true", help="no coolant")
    p.add_argument("--model", default="roughness_model.joblib")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="roughml", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("generate", help="write a synthetic experiment CSV")
    p.add_argument("--n", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="turning_data.csv")
    p.set_defaults(func=cmd_generate)

    p = sub.add_parser("train", help="train (on your CSV or synthetic data) and benchmark")
    p.add_argument("--csv", help="your measurements; columns as in README")
    p.add_argument("--n", type=int, default=600, help="synthetic training rows")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="roughness_model.joblib")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("predict", help="predict Ra for one set of cutting conditions")
    p.add_argument("--vc", type=float, required=True, help="cutting speed (m/min)")
    p.add_argument("--feed", type=float, required=True, help="feed (mm/rev)")
    p.add_argument("--ap", type=float, required=True, help="depth of cut (mm)")
    _add_setup(p)
    p.set_defaults(func=cmd_predict)

    p = sub.add_parser("optimize", help="max MRR subject to an Ra spec")
    p.add_argument("--ra-max", type=float, required=True, help="Ra spec (um), e.g. 1.6")
    p.add_argument("--vc-min", type=float, default=50)
    p.add_argument("--vc-max", type=float, default=350)
    p.add_argument("--ap-min", type=float, default=0.2)
    p.add_argument("--ap-max", type=float, default=3.0)
    _add_setup(p)
    p.set_defaults(func=cmd_optimize)

    args = ap.parse_args(argv)
    args.func(args)
