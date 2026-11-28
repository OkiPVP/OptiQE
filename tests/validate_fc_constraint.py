"""
Validation of the fC(0) / fC'(0) constraint machinery.

Three things have to hold before the option is trustworthy:

  the closed forms are right
      fc0_and_slope returns analytic expressions transcribed from a sympy
      derivation. They are checked against numerical differentiation of the
      fC(x) functions themselves, at a spread of parameter points, so a mistyped
      sign cannot survive. This is the same discipline the Tauc-Lorentz work
      needed for the same reason.

  the scaling invariance is exact
      fC(x) is unchanged by multiplying the diffusion coefficient and every
      velocity by a common factor. If that is exact, D and Da are not
      independent parameters of a collection spectrum and must never be offered
      as free alongside the velocities.

  the constraint does what it claims
      a round trip: generate an EQE from known parameters, read off the model's
      own fC(0) and fC'(0), feed them back as the constraint, and check the fit
      recovers the parameters. And the infeasibility test must fire on a pair
      the model genuinely cannot produce, while staying quiet on one it can.

Usage:
    python tests/validate_fc_constraint.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np

from tmm.fc_fit import (MIN_A_ACTIVE_FOR_IQE, FCConstraint, ProfileContext,
                        check_feasibility, iqe_from_fc, model_iqe,
                        eqe_from_fc, fit_fc)
from tmm.fc_models import (AMBIPOLAR_MODELS, MODELS, NM_PER_CM, eq20_invert,
                           fc0_and_slope, fc_from_pair)

PASS, FAIL = 0, 0


def check(name, ok, detail=""):
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"  PASS  {name}" + (f"   {detail}" if detail else ""))
    else:
        FAIL += 1
        print(f"  FAIL  {name}" + (f"   {detail}" if detail else ""))


POINTS = {
    "diffusion": [dict(d=600e-7, L=700e-7, D=0.5, S=1e3, Sext=1e3),
                  dict(d=900e-7, L=310e-7, D=0.07, S=2.2e4, Sext=8.3e2),
                  dict(d=400e-7, L=4200e-7, D=3.1, S=1.0, Sext=1e6)],
    "drift_diffusion": [dict(d=600e-7, L=700e-7, D=0.5, S=1e3, Sext=1e3,
                             field_V_per_cm=2e4),
                        dict(d=800e-7, L=250e-7, D=0.11, S=5e3, Sext=4e2,
                             field_V_per_cm=1.2e5),
                        dict(d=500e-7, L=900e-7, D=1.7, S=10.0, Sext=1e5,
                             field_V_per_cm=0.0)],
    "ambipolar_symmetric": [dict(d=600e-7, La=700e-7, Da=0.5, Sext_eff=1e3),
                            dict(d=1200e-7, La=180e-7, Da=0.02, Sext_eff=7e4),
                            dict(d=300e-7, La=5000e-7, Da=2.4, Sext_eff=15.0)],
    "ambipolar_back": [dict(d=600e-7, La=700e-7, Da=0.5, Sext=1e3, Sb=1e2),
                       dict(d=950e-7, La=420e-7, Da=0.13, Sext=6e3, Sb=9.0),
                       dict(d=450e-7, La=1900e-7, Da=1.1, Sext=90.0, Sb=1e-2)],
    "ambipolar_general": [dict(d=600e-7, La=700e-7, Da=0.5, Sext_f=1e3,
                               Sext_b=1e3, Sf=1e2, Sb=1e2),
                          dict(d=550e-7, La=550e-7, Da=0.8, Sext_f=2.3e3,
                               Sext_b=7.1e2, Sf=3.7e1, Sb=4.4e2),
                          dict(d=700e-7, La=2100e-7, Da=0.05, Sext_f=4e4,
                               Sext_b=1.1e2, Sf=1.0, Sb=8.8e1)],
}


def closed_forms():
    print("\nclosed-form fC(0) and fC'(0) vs numerical differentiation")
    worst0 = worst1 = 0.0
    for key, pts in POINTS.items():
        f = MODELS[key].func
        for v in pts:
            fc0_a, sl_a = fc0_and_slope(key, v)
            fc0_n = float(f(np.array([0.0]), **v)[0])
            h = max(v["d"] * 1e-6, 1e-12)
            sl_n = (float(f(np.array([h]), **v)[0])
                    - float(f(np.array([-h]), **v)[0])) / (2 * h)
            e0 = abs(fc0_a - fc0_n)
            e1 = abs(sl_a - sl_n) / max(abs(sl_n), 1e-30)
            worst0, worst1 = max(worst0, e0), max(worst1, e1)
    check("fC(0) matches the model function", worst0 < 1e-12,
          f"worst absolute {worst0:.2e}")
    check("fC'(0) matches a central difference", worst1 < 1e-6,
          f"worst relative {worst1:.2e}")


def scaling_invariance():
    print("\nexact invariance under a common rescaling of D and all velocities")
    scale_keys = {"diffusion": ["D", "S", "Sext"],
                  "drift_diffusion": ["D", "S", "Sext"],
                  "ambipolar_symmetric": ["Da", "Sext_eff"],
                  "ambipolar_back": ["Da", "Sext", "Sb"],
                  "ambipolar_general": ["Da", "Sext_f", "Sext_b", "Sf", "Sb"]}
    worst = 0.0
    for key, pts in POINTS.items():
        f = MODELS[key].func
        for v in pts:
            x = np.linspace(0.0, v["d"], 40)
            base = f(x, **v)
            for c in (0.1, 7.0, 250.0):
                v2 = dict(v)
                for k in scale_keys[key]:
                    v2[k] = v[k] * c
                worst = max(worst, float(np.max(np.abs(f(x, **v2) - base))))
    check("fC(x) is invariant, so D and Da are not free parameters",
          worst < 1e-12, f"worst |delta fC| {worst:.2e}")


def eq20_inversion():
    print("\neq 20 inversion")
    d = 600e-7
    ok_all = True
    for La_nm, Sext_eff, Da in ((700, 1e3, 0.5), (300, 1e2, 0.5),
                                (1500, 1e4, 0.9), (2500, 5e2, 0.05)):
        La = La_nm * 1e-7
        v = dict(d=d, La=La, Da=Da, Sext_eff=Sext_eff)
        fc0, sl = fc0_and_slope("ambipolar_symmetric", v)
        inv = eq20_invert(fc0, sl, d)
        w_true = Da / (La * Sext_eff)
        ok = (inv["feasible"]
              and abs(inv["La"] - La) / La < 1e-6
              and abs(inv["w"] - w_true) / max(w_true, 1e-12) < 1e-6)
        ok_all &= ok
    check("recovers La and w from the pair, exactly", ok_all)

    # a pair the model cannot make: take a feasible one and raise fC(0) past
    # the bulk-recombination cap while holding the slope
    v = dict(d=d, La=700e-7, Da=0.5, Sext_eff=1e9)      # w -> 0, on the boundary
    fc0, sl = fc0_and_slope("ambipolar_symmetric", v)
    inv_edge = eq20_invert(fc0, sl, d)
    check("the w = 0 boundary is feasible", inv_edge["feasible"],
          f"w = {inv_edge['w']:.2e}")
    inv_bad = eq20_invert(fc0 * 1.02, sl, d)
    check("just past the boundary is infeasible", not inv_bad["feasible"],
          f"w = {inv_bad['w']:.4f}")
    check("and it says why", "negative extraction velocity" in inv_bad["reason"])

    check("fC(0) > 1 is rejected as an optical problem",
          "optical problem" in eq20_invert(1.05, sl, d)["reason"])
    check("a non-negative slope is rejected",
          "rise with depth" in eq20_invert(0.9, +1.0, d)["reason"])


def make_ctx(d_cm, npos=90, nlam=60):
    """A synthetic but realistic generation profile: absorption falling with depth."""
    x = (np.arange(npos) + 0.5) * (d_cm / npos)
    lam = np.linspace(400.0, 800.0, nlam)
    alpha = np.geomspace(2e5, 3e3, nlam)          # cm^-1, strong to weak
    G = np.exp(-alpha[:, None] * x[None, :])
    G /= G.sum(axis=1, keepdims=True)
    A = 0.9 * (1.0 - np.exp(-alpha * d_cm))
    return ProfileContext(lam_nm=lam, x_cm=x, G=G, A_active=A, d_cm=d_cm)


def round_trip():
    print("\nround trip: constrain with the model's own fC(0) and fC'(0)")
    d = 600e-7
    ctx = make_ctx(d)
    truth = dict(d=d, La=700e-7, Da=0.5, Sext=800.0, Sb=50.0)
    fc_true = MODELS["ambipolar_back"].func(ctx.x_cm, **truth)
    eqe = eqe_from_fc(fc_true, ctx)
    fc0_t, sl_t = fc0_and_slope("ambipolar_back", truth)

    con = FCConstraint(fc0=fc0_t, fc0_sigma=0.002,
                       fc_prime_per_nm=sl_t / NM_PER_CM,
                       fc_prime_sigma=abs(sl_t / NM_PER_CM) * 0.02,
                       mode="weighted")
    start = dict(truth); start["La"] = 400e-7; start["Sext"] = 5e3
    feas = check_feasibility("ambipolar_back", start, ["La", "Sext"], con)
    check("the true pair is feasible", bool(feas), feas.reason[:60])

    r = fit_fc("ambipolar_back", start, ["La", "Sext"], ctx,
               ctx.lam_nm, eqe, constraint=con)
    check("the constrained fit recovers La",
          abs(r.values["La"] - truth["La"]) / truth["La"] < 0.05,
          f"{r.values['La']*NM_PER_CM:.0f} nm vs {truth['La']*NM_PER_CM:.0f}")
    check("and reproduces fC(0) to well inside its sigma",
          abs(r.fc0_pull) < 1.0, f"pull {r.fc0_pull:+.2f} sigma")
    check("and reproduces fC'(0) to well inside its sigma",
          abs(r.fc_prime_pull) < 1.0, f"pull {r.fc_prime_pull:+.2f} sigma")
    check("the reported RMSE describes the data, not the constraint",
          r.rmse < 1e-3, f"RMSE {r.rmse:.2e}")

    con_hard = FCConstraint(fc0=fc0_t, fc0_sigma=0.002,
                            fc_prime_per_nm=sl_t / NM_PER_CM,
                            fc_prime_sigma=abs(sl_t / NM_PER_CM) * 0.02,
                            mode="hard")
    rh = fit_fc("ambipolar_back", start, ["La", "Sext"], ctx,
                ctx.lam_nm, eqe, constraint=con_hard)
    check("hard mode drives both pulls to essentially zero",
          abs(rh.fc0_pull) < 0.01 and abs(rh.fc_prime_pull) < 0.01,
          f"pulls {rh.fc0_pull:+.3f}, {rh.fc_prime_pull:+.3f}")


def pair_form():
    """fC(x) = fC(0) cosh(x/La) + fC'(0) La sinh(x/La), for every ambipolar model."""
    print("\nthe ambipolar solution through its own fC(0) and fC'(0)")
    worst = 0.0
    for key in AMBIPOLAR_MODELS:
        for v in POINTS[key]:
            x = np.linspace(0.0, v["d"], 60)
            fc0, sl = fc0_and_slope(key, v)
            worst = max(worst, float(np.max(np.abs(
                fc_from_pair(x, v["La"], fc0, sl) - MODELS[key].func(x, **v)))))
    check("it reproduces eq 20, 23 and 25 at every test point", worst < 1e-9,
          f"worst |delta fC| {worst:.2e}")
    big = fc_from_pair(np.array([0.0, 1.0]), 1e-9, 0.9, -1e5)
    check("a very short La gives finite numbers, not an overflow",
          bool(np.all(np.isfinite(big))))


def pair_round_trip():
    print("\nfit through the measured pair, La the only free parameter")
    d = 600e-7
    ctx = make_ctx(d)
    truth = dict(d=d, La=700e-7, Da=0.5, Sext=800.0, Sb=50.0)
    eqe = eqe_from_fc(MODELS["ambipolar_back"].func(ctx.x_cm, **truth), ctx)
    fc0_t, sl_t = fc0_and_slope("ambipolar_back", truth)
    pair = FCConstraint(fc0=fc0_t, fc0_sigma=0.002, fc_prime_per_nm=sl_t / NM_PER_CM,
                        fc_prime_sigma=abs(sl_t / NM_PER_CM) * 0.02)
    start = dict(truth)
    start["La"] = 300e-7
    start["Sext"] = 7.0                      # not used: must not matter
    r = fit_fc("ambipolar_back", start, ["La"], ctx, ctx.lam_nm, eqe, pair=pair)
    check("La is recovered", abs(r.values["La"] - truth["La"]) / truth["La"] < 1e-3,
          f"{r.values['La'] * NM_PER_CM:.1f} nm vs {truth['La'] * NM_PER_CM:.0f}")
    check("the other parameters are left as typed",
          r.values["Sext"] == 7.0 and r.values["Sb"] == truth["Sb"])
    check("the result says the pair was exact",
          r.constraint_mode == "pair" and r.fc0_pull == 0.0
          and r.fc0_model == pair.fc0)
    check("and fC(0) of the returned curve is the measured one",
          abs(float(r.fc_x[0]) - pair.fc0) < 5e-3,
          f"{r.fc_x[0]:.4f} vs {pair.fc0:.4f} (first grid cell is at x = d/180)")
    for bad, why in (((["La", "Sext"]), "two free parameters"),):
        try:
            fit_fc("ambipolar_back", start, bad, ctx, ctx.lam_nm, eqe, pair=pair)
            ok = False
        except ValueError:
            ok = True
        check(f"refused with {why}", ok)
    try:
        fit_fc("diffusion", dict(d=d, L=700e-7, D=0.5, S=1e3, Sext=1e3), ["L"], ctx,
               ctx.lam_nm, eqe, pair=pair)
        ok = False
    except ValueError:
        ok = True
    check("and for a model that is not ambipolar", ok)


def unconstrained_unchanged():
    print("\nan unconstrained fit is untouched by the new code path")
    d = 600e-7
    ctx = make_ctx(d)
    truth = dict(d=d, La=700e-7, Da=0.5, Sext=800.0, Sb=50.0)
    eqe = eqe_from_fc(MODELS["ambipolar_back"].func(ctx.x_cm, **truth), ctx)
    start = dict(truth); start["La"] = 500e-7
    r = fit_fc("ambipolar_back", start, ["La"], ctx, ctx.lam_nm, eqe)
    check("still converges with constraint=None",
          abs(r.values["La"] - truth["La"]) / truth["La"] < 0.02,
          f"{r.values['La']*NM_PER_CM:.0f} nm")
    check("and reports no constraint diagnostics",
          r.constraint_mode == "" and not np.isfinite(r.fc0_pull))


def fits_at_the_iqe_level():
    """
    The fit compares transport against transport.

    Three things have to hold. The model's IQE has to be the EQE divided by the
    absorptance, since that is the identity the whole change rests on. A fit at
    the IQE level has to recover a parameter it was given, which is the ordinary
    round trip. And the two levels have to give different answers on the same
    data, because if they did not there would have been nothing to change: the
    IQE residual carries a 1/A_active weight that the EQE residual does not.
    """
    print("\nthe fit runs at the IQE level, and the two levels differ")
    d = 600e-7
    ctx = make_ctx(d)
    truth = dict(d=d, La=700e-7, Da=0.5, Sext=800.0, Sb=50.0)
    fc_true = MODELS["ambipolar_back"].func(ctx.x_cm, **truth)

    eqe = eqe_from_fc(fc_true, ctx)
    iqe = iqe_from_fc(fc_true, ctx)
    check("IQE times the absorber's absorptance is the EQE",
          float(np.max(np.abs(iqe * ctx.A_active - eqe))) < 1e-12,
          f"max deviation {np.max(np.abs(iqe * ctx.A_active - eqe)):.2e}")
    check("and a perfectly collecting absorber gives IQE = 1 everywhere",
          float(np.max(np.abs(iqe_from_fc(np.ones_like(ctx.x_cm), ctx) - 1.0))) < 1e-12)

    start = dict(truth)
    start["La"] = 500e-7
    r = fit_fc("ambipolar_back", start, ["La"], ctx, ctx.lam_nm, eqe)
    check("the default level is IQE", r.level == "iqe", r.level)
    check("an IQE fit recovers the parameter it was given",
          abs(r.values["La"] - truth["La"]) / truth["La"] < 0.02,
          f"{r.values['La']*NM_PER_CM:.0f} nm against {truth['La']*NM_PER_CM:.0f}")
    check("and it carries both levels on the result",
          r.iqe_model is not None and r.iqe_measured is not None
          and r.lam_fit is not None)
    check("the model IQE on the result agrees with a direct evaluation",
          float(np.max(np.abs(r.iqe_model - model_iqe(MODELS["ambipolar_back"],
                                                      r.values, ctx)))) < 1e-12)

    # Noise the two levels can weigh differently: a small offset at the weakly
    # absorbed end, where 1/A_active is large. The EQE fit barely notices it and
    # the IQE fit must not agree with the EQE fit about what it means.
    noisy = eqe.copy()
    noisy[-8:] *= 1.05
    r_iqe = fit_fc("ambipolar_back", start, ["La"], ctx, ctx.lam_nm, noisy)
    r_eqe = fit_fc("ambipolar_back", start, ["La"], ctx, ctx.lam_nm, noisy,
                   level="eqe")
    # How far apart they land depends on how far the absorptance falls across
    # the band, since 1/A_active is the weight the IQE residual carries and the
    # EQE residual does not. This synthetic profile only reaches A = 0.15 at its
    # weak end, so the lever is about sevenfold and the two answers separate by
    # a few tenths of a percent. A real absorber falls further and separates
    # further. The check is that they separate at all, well clear of the
    # optimizer's own reproducibility, and the size is printed rather than
    # asserted.
    spread = abs(r_iqe.values["La"] - r_eqe.values["La"]) / truth["La"]
    check("the two levels disagree on data with a weakly absorbed disturbance",
          spread > 0.002,
          f"IQE {r_iqe.values['La']*NM_PER_CM:.1f} nm, "
          f"EQE {r_eqe.values['La']*NM_PER_CM:.1f} nm, "
          f"{spread*100:.2f}% apart, with A_active falling to "
          f"{ctx.A_active.min():.3f}")
    check("and the EQE path is still reachable for reproducing old numbers",
          r_eqe.level == "eqe")

    # A nearly transparent absorber makes EQE/A_active enormous and meaningless.
    # Those points are dropped rather than allowed to set the answer.
    ctx_thin = make_ctx(d)
    ctx_thin.A_active = ctx_thin.A_active.copy()
    ctx_thin.A_active[-10:] = 1e-6
    kept = fit_fc("ambipolar_back", start, ["La"], ctx_thin, ctx_thin.lam_nm,
                  eqe_from_fc(fc_true, ctx_thin))
    check("points below the absorptance floor are excluded from an IQE fit",
          len(kept.lam_fit) == len(ctx_thin.lam_nm) - 10,
          f"{len(kept.lam_fit)} of {len(ctx_thin.lam_nm)} kept, floor "
          f"{MIN_A_ACTIVE_FOR_IQE:g}")


def infeasible_is_caught():
    print("\ninfeasibility, measured in sigma rather than exactly")
    d = 628e-7
    start = dict(d=d, La=700e-7, Da=0.5, Sext_eff=1e3)

    # The real IAAc pair. Inverted at its central values it needs w < 0, so an
    # exact test calls it refuted. It is not: the excursion is about 1.4 sigma,
    # and an earlier version of this module got that wrong on real data.
    con = FCConstraint(fc0=0.9841, fc0_sigma=0.0065,
                       fc_prime_per_nm=-1.092e-4, fc_prime_sigma=2.759e-5)
    inv = eq20_invert(con.fc0, con.slope_per_cm(), d)
    check("the exact inversion does report w < 0 at the central values",
          not inv["feasible"] and inv["w"] < 0, f"w = {inv['w']:.4f}")
    rep = check_feasibility("ambipolar_symmetric", start, None, con)
    check("but the sigma-weighted verdict is reachable", bool(rep),
          f"worst {rep.detail['worst_sigma']:.2f} sigma")
    check("and it says the excursion is not negligible",
          "sigma" in rep.reason, rep.reason[:60])
    check("the exact inversion is still carried in the detail",
          "fc0_cap" in rep.detail and rep.detail["fc0_cap"] < con.fc0)

    start25 = dict(d=d, La=700e-7, Da=0.5, Sext=1e3, Sb=1e2)
    rep25 = check_feasibility("ambipolar_back", start25, None, con)
    check("eq 25 reaches the same pair comfortably", bool(rep25),
          f"worst {rep25.detail['worst_sigma']:.2f} sigma")

    # narrowing the free set can make the same pair unreachable, and that is a
    # statement about the fit configuration, not about the model
    rep_narrow = check_feasibility("ambipolar_back", start25, ["La", "Sb"], con)
    check("with only (La, Sb) free it is not reachable",
          not rep_narrow.feasible,
          f"worst {rep_narrow.detail['worst_sigma']:.1f} sigma")

    # something no model can do
    con_bad = FCConstraint(fc0=1.05, fc0_sigma=0.002,
                           fc_prime_per_nm=-1e-4, fc_prime_sigma=1e-6)
    rep_bad = check_feasibility("ambipolar_symmetric", start, None, con_bad)
    check("fC(0) > 1 is rejected outright", not rep_bad.feasible,
          rep_bad.reason[:60])

    con_steep = FCConstraint(fc0=0.999, fc0_sigma=1e-5,
                             fc_prime_per_nm=-8e-4, fc_prime_sigma=1e-7)
    rep_steep = check_feasibility("ambipolar_symmetric", start, None, con_steep)
    check("a steep slope with fC(0) at 1 is genuinely unreachable",
          not rep_steep.feasible,
          f"worst {rep_steep.detail['worst_sigma']:.0f} sigma")

    v = dict(d=d, La=900e-7, Da=0.5, Sext_eff=2e3)
    fc0, sl = fc0_and_slope("ambipolar_symmetric", v)
    con_ok = FCConstraint(fc0=fc0, fc0_sigma=0.005,
                          fc_prime_per_nm=sl / NM_PER_CM,
                          fc_prime_sigma=abs(sl / NM_PER_CM) * 0.05)
    rep_ok = check_feasibility("ambipolar_symmetric", start, None, con_ok)
    check("a pair generated by the model itself is clean", bool(rep_ok)
          and rep_ok.reason == "", f"worst {rep_ok.detail['worst_sigma']:.2f}")


def main():
    print("=" * 72)
    print("fC(0) / fC'(0) constraint validation")
    print("=" * 72)
    closed_forms()
    scaling_invariance()
    eq20_inversion()
    round_trip()
    pair_form()
    pair_round_trip()
    unconstrained_unchanged()
    fits_at_the_iqe_level()
    infeasible_is_caught()
    print("\n" + "=" * 72)
    print(f"{PASS} passed, {FAIL} failed")
    print("=" * 72)
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
