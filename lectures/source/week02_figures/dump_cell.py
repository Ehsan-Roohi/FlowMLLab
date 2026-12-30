
import numpy as _n
_d = dict(logKn=df.log10_Kn, alpha=df.alpha, Pi=df.Pi, Theta=df.Theta, Q=df.Qstar, X_train=X_train, X_train_s=X_train_s, y_test=y_test,
 h_loss=history.history["loss"], h_val=history.history["val_loss"], e_loss=extrap_hist.history["loss"], e_val=extrap_hist.history["val_loss"],
 plog=profile_logKn, pref=profile_reference, map_logKn=map_logKn, map_Pi=map_Pi, mref=map_reference, ptheta=[error_points, error_flows],
 Pi_grid=Pi_grid, mono_ref=Q_mono_reference, mono=Q_mono_pred, viol=violations)
for _k, _f in inside_models.items(): _d["in_"+_k[:3]] = _n.asarray(_f(profile_X)).reshape(-1); _d["test_"+_k[:3]] = test_predictions[_k]
for _k, _f in low_models.items(): _d["low_"+_k[:3]] = _n.asarray(_f(profile_X)).reshape(-1); _d["map_"+_k[:3]] = _n.asarray(_f(map_X)).reshape(-1)
_deg = {}
for _m in (80, len(X_train)):
    _deg[_m] = [[metrics(y_train[:_m], _g.predict(X_train[:_m].astype(float)))[0], metrics(y_val, _g.predict(X_val.astype(float)))[0], _g[1].n_output_features_] for _g in [make_polynomial(int(q)).fit(X_train[:_m].astype(float), y_train[:_m].ravel().astype(float)) for q in degrees]]
_d["deg80"], _d["degall"] = _deg[80], _deg[len(X_train)]
_n.savez(OUT_NPZ, **_d)
import json as _j
_j.dump(dict(inside=summary.to_dict(), outside=comparison.to_dict(), regime=regime_table.to_dict(), kn=kn_table.to_dict(), epochs=[len(history.history["loss"]), len(extrap_hist.history["loss"])], best=[int(_n.argmin(history.history["val_loss"]))+1, int(_n.argmin(extrap_hist.history["val_loss"]))+1], n=[len(X_low_fit), len(X_low_val), len(X_low_test), len(X_high)], params=int(model.count_params())), open(OUT_NPZ.replace(".npz", ".json"), "w"), indent=1, default=float)

_j.dump({f"{r:g}/{s}": [float(v.min()), int(v.argmin())+1] for (r, s), v in study.items()}, open(OUT_NPZ.replace(".npz", "_rates.json"), "w"), indent=1)
