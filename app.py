"""Streamlit interface for the stochastic simulation platform.

Screen 1 ("Model & Simulate") puts everything on one page, in three columns:
    controls | model editor | plot
Screen 2 ("Validation") runs V1-V5 using the same model, seed, runs, end time and
grid spacing as screen 1.

Results are stored in st.session_state, so changing which species are plotted or
turning the individual-run overlay on and off never re-runs a simulation.
"""
import inspect
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from stochsim import parse_model, ModelError, gillespie, run_ensemble, to_antimony
from stochsim import validation as V

HERE = os.path.dirname(os.path.abspath(__file__))
EXAMPLE = open(os.path.join(HERE, "example_model.txt")).read()
MAX_STORED = 5_000_000          # max numbers kept for the "individual runs" overlay

# newer Streamlit versions replace use_container_width with width=
_NEW_API = "width" in inspect.signature(st.button).parameters
STRETCH = {"width": "stretch"} if _NEW_API else {"use_container_width": True}
NATURAL = {"width": "content"} if _NEW_API else {"use_container_width": False}

st.set_page_config(page_title="Stochastic Simulator", layout="wide")
st.markdown("""
<style>
  .block-container {padding-top: 3.2rem; padding-bottom: 1rem;}
  h1 {font-size: 1.5rem !important; padding: 0 0 .2rem 0 !important;}
  textarea {font-family: ui-monospace, Menlo, Consolas, monospace !important; font-size: 0.85rem !important;}
</style>""", unsafe_allow_html=True)
st.title("Stochastic Simulation Platform")

ss = st.session_state
ss.setdefault("model_text", EXAMPLE)
ss.setdefault("result", None)
ss.setdefault("val", {})
ss.setdefault("set_mode", "Single run")
ss.setdefault("set_t_end", 50.0)
ss.setdefault("set_seed", 1)
ss.setdefault("set_n", 200)
ss.setdefault("set_dt", 1.0)

tab_sim, tab_val = st.tabs(["Model & Simulate", "Validation"])


def parse_current():
    try:
        return parse_model(ss["model_text"]), None
    except ModelError as e:
        return None, str(e)


model, error = parse_current()


# =====================================================================
# MODEL & SIMULATE  (one screen)
# =====================================================================
with tab_sim:
    c_ctrl, c_model, c_plot = st.columns([1.05, 1.9, 2.9], gap="medium")

    # ---------------- left: controls ----------------
    with c_ctrl:
        st.markdown("**Simulation**")
        st.radio("What to run", ["Single run", "Ensemble"], key="set_mode", horizontal=True,
                 help="A single run is one random trajectory. An ensemble runs the model N times "
                      "and shows the mean ± standard deviation.")
        a, b = st.columns(2)
        a.number_input("End time", min_value=0.001, step=10.0, key="set_t_end")
        b.number_input("Random seed", min_value=0, step=1, key="set_seed",
                       help="The same seed always gives the same result.")
        ens = ss["set_mode"] == "Ensemble"
        a, b = st.columns(2)
        a.number_input("Runs (N)", min_value=2, max_value=20000, step=50, key="set_n", disabled=not ens)
        b.number_input("Grid dt", min_value=0.0001, step=0.5, key="set_dt", disabled=not ens,
                       help="Time step used to put every run on a common grid.")
        run_clicked = st.button("▶ Run simulation", type="primary", **STRETCH,
                                disabled=model is None)

        st.markdown("**Plot** (updates instantly)")
        if model:
            show_default = [s for s in model.species if s not in model.boundary][:4] or model.species[:4]
            chosen = st.multiselect("Species", model.species, default=show_default,
                                    key="chosen_" + "_".join(model.species))
        else:
            chosen = []
        res_now = ss["result"]
        show_runs, n_show = False, 0
        if res_now and res_now["mode"] == "Ensemble":
            if res_now["has_runs"]:
                show_runs = st.checkbox("Overlay individual runs")
                if show_runs:
                    n_show = st.slider("How many", 1, res_now["n"], min(20, res_now["n"]))
            else:
                st.caption("Individual runs are not stored for this size. Use a smaller N or larger dt.")

    # ---------------- middle: model editor ----------------
    with c_model:
        st.markdown("**Model**")
        up = st.file_uploader("Load a model file", type=["txt", "ant"], label_visibility="collapsed")
        if up is not None and ss.get("loaded_file") != up.file_id:
            ss["loaded_file"] = up.file_id
            ss["model_text"] = up.getvalue().decode("utf-8")
            st.rerun()
        st.text_area("Model text", key="model_text", height=340, label_visibility="collapsed",
                     help="One statement per line. Lines starting with # are comments.")
        model, error = parse_current()          # re-parse after any edit
        if error:
            st.error(error)
        else:
            nev = len(model.events)
            st.success(f"Model OK: {len(model.species)} species, {len(model.reactions)} reactions"
                       + (f", {nev} event{'s' if nev != 1 else ''}" if nev else ""))
        b1, b2 = st.columns(2)
        if b1.button("Reset to example", **STRETCH):
            ss["model_text"] = EXAMPLE
            st.rerun()
        with st.expander("Export (Antimony and SBML)"):
            if model is None:
                st.caption("Fix the model first.")
            else:
                ant = to_antimony(model)
                st.code(ant, language=None)
                st.download_button("Download Antimony (.ant)", ant, "model.ant")
                try:
                    from stochsim.sbml import to_sbml, validate_sbml
                    sbml = to_sbml(model)
                    n_err, n_warn, _ = validate_sbml(sbml)
                    st.download_button("Download SBML Level 3 (.xml)", sbml, "model.xml")
                    st.caption(f"libsbml validator: {n_err} errors, {n_warn} warnings.")
                except ImportError:
                    st.caption("SBML export needs `pip install python-libsbml`.")

    # ---------------- run ----------------
    def settings_key():
        return (ss["model_text"], ss["set_mode"], float(ss["set_t_end"]), int(ss["set_seed"]),
                int(ss["set_n"]), float(ss["set_dt"]))

    def do_run():
        t_end, seed = float(ss["set_t_end"]), int(ss["set_seed"])
        base = {"mode": ss["set_mode"], "t_end": t_end, "seed": seed,
                "species": list(model.species), "key": settings_key()}
        if ss["set_mode"] == "Single run":
            times, states = gillespie(model, t_end, np.random.default_rng(seed))
            ss["result"] = {**base, "times": times, "states": states}
        else:
            n, dt = int(ss["set_n"]), float(ss["set_dt"])
            keep = n * (int(t_end / dt) + 1) * len(model.species) <= MAX_STORED
            with st.spinner(f"Running {n} simulations..."):
                res = run_ensemble(model, t_end, dt, n, seed=seed, keep_runs=keep)
            ss["result"] = {**base, "n": n, "dt": dt, "res": res, "has_runs": keep}

    if model is not None and (run_clicked or ss["result"] is None):
        do_run()
        st.rerun()
    result = ss["result"]

    # ---------------- right: plot ----------------
    with c_plot:
        if result is None:
            st.info("Fix the model, then click **Run simulation**.")
        else:
            if result["key"] != settings_key():
                st.warning("The model or settings have changed since this result was computed. "
                           "Click **Run simulation** to update it.")
            r_sp = result["species"]
            idx = {s: i for i, s in enumerate(r_sp)}
            sel = [s for s in chosen if s in idx]
            if not sel:
                st.info("Pick at least one species to plot.")
            else:
                fig, ax = plt.subplots(figsize=(7.4, 4.6))
                if result["mode"] == "Single run":
                    tp = np.append(result["times"], result["t_end"])
                    sp = np.vstack([result["states"], result["states"][-1]])
                    for s in sel:
                        ax.step(tp, sp[:, idx[s]], where="post", label=s)
                    ax.set_title(f"Single run (seed {result['seed']}), "
                                 f"{len(result['times']) - 1} reaction firings")
                else:
                    res = result["res"]
                    g = res["grid"]
                    for s in sel:
                        i = idx[s]
                        if show_runs and result["has_runs"]:
                            for run in res["runs"][:n_show, :, i]:
                                ax.step(g, run, where="post", color="gray", alpha=0.25, lw=0.7)
                        line, = ax.step(g, res["mean"][:, i], where="post", label=f"{s} mean")
                        ax.fill_between(g, res["mean"][:, i] - res["sd"][:, i],
                                        res["mean"][:, i] + res["sd"][:, i],
                                        step="post", alpha=0.25, color=line.get_color())
                    ax.set_title(f"Ensemble mean ± 1 SD (N = {result['n']}, seed {result['seed']})")
                ax.set_xlabel("time")
                ax.set_ylabel("molecule count")
                ax.legend(loc="best")
                fig.tight_layout()
                st.pyplot(fig, **STRETCH)
                plt.close(fig)

            # data download (always every species)
            if result["mode"] == "Single run":
                df = pd.DataFrame(result["states"], columns=r_sp)
                df.insert(0, "time", result["times"])
                st.download_button("Download CSV", df.to_csv(index=False), "single_run.csv", "text/csv")
            else:
                cols = {"time": result["res"]["grid"]}
                for s in r_sp:
                    cols[f"{s}_mean"] = result["res"]["mean"][:, idx[s]]
                    cols[f"{s}_sd"] = result["res"]["sd"][:, idx[s]]
                st.download_button("Download ensemble CSV", pd.DataFrame(cols).to_csv(index=False),
                                   "ensemble.csv", "text/csv")


# =====================================================================
# VALIDATION
# =====================================================================
TESTS = {
    "V1": ("Steady-state spread",
           "Birth-death model, 1000 runs. At steady state the variance of the final count should "
           "equal its mean (Poisson). Uses your random seed."),
    "V2": ("Tellurium agreement",
           "Your model, run here and in Tellurium on the same grid. Means and SDs should agree "
           "within sampling noise. Uses your model, seed, N, end time and dt."),
    "V3": ("Seed test",
           "Same seed gives identical output; a different seed does not. Uses your model, seed "
           "and end time."),
    "V4": ("Null event",
           "A do-nothing event every 1.0 time units must not change the ensemble mean or SD. "
           "Uses your model, seed, N, end time and dt."),
    "V5": ("Event correctness",
           "Birth-death model with `at time > 20: A = 0`. After t = 20 the mean must follow the "
           "ODE restarted from zero. Uses your seed, N and end time (at least 40)."),
}


def val_inputs():
    return {"text": ss["model_text"], "seed": int(ss["set_seed"]), "n": int(ss["set_n"]),
            "t_end": float(ss["set_t_end"]), "dt": float(ss["set_dt"])}


def val_key(name, p):
    used = {"V1": ("seed",), "V2": ("text", "seed", "n", "t_end", "dt"), "V3": ("text", "seed", "t_end"),
            "V4": ("text", "seed", "n", "t_end", "dt"), "V5": ("seed", "n", "t_end")}[name]
    return tuple(p[k] for k in used)


def run_test(name):
    p = val_inputs()
    needs_model = name in ("V2", "V3", "V4")
    if needs_model and error:
        res = {"passed": None, "fig": None, "settings": {},
               "message": "Fix the model on the Model & Simulate screen first: " + error}
    elif name == "V1":
        res = V.run_v1(n_runs=1000, t_end=100.0, seed=p["seed"])
    elif name == "V2":
        res = V.run_v2(model_text=p["text"], n_runs=p["n"], t_end=p["t_end"], dt=p["dt"], seed=p["seed"])
    elif name == "V3":
        res = V.run_v3(seed=p["seed"], model_text=p["text"], t_end=p["t_end"])
    elif name == "V4":
        res = V.run_v4(model_text=p["text"], n_runs=p["n"], t_end=p["t_end"], dt=p["dt"], seed=p["seed"])
    else:
        res = V.run_v5(n_runs=p["n"], t_end=p["t_end"], seed=p["seed"])
    if res.get("fig") is not None:
        plt.close(res["fig"])
    ss["val"][name] = {"res": res, "key": val_key(name, p)}


with tab_val:
    p = val_inputs()
    top1, top2 = st.columns([3, 1])
    top1.caption(f"Tests use the settings from the Model & Simulate screen: seed {p['seed']}, "
                 f"N = {p['n']}, end time {p['t_end']:g}, dt {p['dt']:g}, and your current model. "
                 "Change them there and re-run.")
    if top2.button("Run all tests", type="primary", **STRETCH):
        with st.spinner("Running V1-V5 (about a minute)..."):
            for t in TESTS:
                run_test(t)

    # compact status row
    cols = st.columns(len(TESTS))
    for col, t in zip(cols, TESTS):
        entry = ss["val"].get(t)
        if entry is None:
            col.markdown(f"**{t}** · not run")
        else:
            r = entry["res"]
            stale = entry["key"] != val_key(t, p)
            mark = "n/a" if r["passed"] is None else ("PASS" if r["passed"] else "FAIL")
            col.markdown(f"**{t}** · {mark}" + (" (out of date)" if stale else ""))

    for tab, (t, (title, desc)) in zip(st.tabs([f"{t} {v[0]}" for t, v in TESTS.items()]), TESTS.items()):
        with tab:
            left, right = st.columns([1, 1.7], gap="medium")
            with left:
                st.caption(desc)
                if st.button(f"Run {t}", key=f"run_{t}"):
                    with st.spinner("Running..."):
                        run_test(t)
                entry = ss["val"].get(t)
                if entry:
                    r = entry["res"]
                    if r["passed"] is None:
                        st.warning(r["message"])
                    elif r["passed"]:
                        st.success("PASS: " + r["message"])
                    else:
                        st.error("FAIL: " + r["message"])
                    if entry["key"] != val_key(t, p):
                        st.warning("Settings have changed since this ran. Click Run again.")
                    if r.get("settings"):
                        st.caption("Used: " + ", ".join(f"{k} {v}" for k, v in r["settings"].items()))
            with right:
                if entry and entry["res"].get("fig") is not None:
                    st.pyplot(entry["res"]["fig"], **NATURAL)
