import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize

DATA_PATH = "Quinidine.csv"

st.set_page_config(page_title="Quinidine ODE (RK4)", layout="centered")

# -------------------------
# RK4 + simulator
# -------------------------
def rhs_elim(t, C, k):
    return -k * C

def rk4_step_elim(t, C, h, k):
    k1 = rhs_elim(t, C, k)
    k2 = rhs_elim(t + h/2, C + h*k1/2, k)
    k3 = rhs_elim(t + h/2, C + h*k2/2, k)
    k4 = rhs_elim(t + h,   C + h*k3,   k)
    return C + (h/6)*(k1 + 2*k2 + 2*k3 + k4)

def simulate_conc_with_doses(t_obs, dose_times, doses, k, V, C0=0.0, dt=0.5, round_key=4):
    t_obs = np.asarray(t_obs, dtype=float)
    order = np.argsort(t_obs)
    t_sorted = t_obs[order]

    t0 = float(t_sorted[0])
    t_sorted_rel = t_sorted - t0

    dose_times = np.asarray(dose_times, dtype=float) - t0
    doses = np.asarray(doses, dtype=float)

    dose_dict = {}
    for td, d in zip(dose_times, doses):
        key = round(float(td), round_key)
        dose_dict[key] = dose_dict.get(key, 0.0) + float(d)

    obs_keys = [round(float(x), round_key) for x in t_sorted_rel]
    obs_set = set(obs_keys)

    checkpoints = sorted(set(list(dose_dict.keys()) + list(obs_set)))

    C = float(C0)
    t_curr = 0.0
    pred_at_obs = {}

    for t_next_key in checkpoints:
        t_next = float(t_next_key)

        while t_curr + dt < t_next - 1e-12:
            C = rk4_step_elim(t_curr, C, dt, k)
            t_curr += dt

        h_last = t_next - t_curr
        if h_last > 1e-12:
            C = rk4_step_elim(t_curr, C, h_last, k)
            t_curr = t_next

        if t_next_key in dose_dict:
            C += dose_dict[t_next_key] / V

        if t_next_key in obs_set:
            pred_at_obs[t_next_key] = C

    pred_sorted = np.array([pred_at_obs[k] for k in obs_keys], dtype=float)
    pred = np.empty_like(pred_sorted)
    pred[order] = pred_sorted
    return pred

# -------------------------
# Load data
# -------------------------
@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])
    df["Subject"] = pd.to_numeric(df["Subject"], errors="coerce")
    df["time"] = pd.to_numeric(df["time"], errors="coerce")
    df["conc"] = pd.to_numeric(df["conc"], errors="coerce")
    df["dose"] = pd.to_numeric(df["dose"], errors="coerce")
    df = df.dropna(subset=["Subject", "time"]).sort_values(["Subject", "time"]).reset_index(drop=True)
    return df

@st.cache_data
def fit_params_for_subject(df_sub):
    sub_conc = df_sub.dropna(subset=["conc"])[["time", "conc"]].sort_values("time")
    sub_dose = df_sub.dropna(subset=["dose"])[["time", "dose"]].sort_values("time")
    sub_dose = sub_dose.groupby("time", as_index=False)["dose"].sum()

    t_obs = sub_conc["time"].values.astype(float)
    C_obs = sub_conc["conc"].values.astype(float)
    dose_times = sub_dose["time"].values.astype(float)
    doses = sub_dose["dose"].values.astype(float)

    if len(t_obs) < 3 or len(dose_times) < 1:
        return None

    n = len(t_obs)
    n_test = max(1, int(0.20 * n))
    t_train, C_train = t_obs[:-n_test], C_obs[:-n_test]
    t_test,  C_test  = t_obs[-n_test:], C_obs[-n_test:]

    maxC = float(np.nanmax(C_train))
    medDose = float(np.nanmedian(doses)) if len(doses) else 200.0
    V0 = max(1e-3, medDose / max(maxC, 1e-3))
    k0 = 0.002

    def loss(theta):
        k, V = theta
        if k <= 0 or V <= 0:
            return 1e30
        pred = simulate_conc_with_doses(t_train, dose_times, doses, k=k, V=V, C0=0.0, dt=0.5)
        return np.mean((pred - C_train) ** 2)

    res = minimize(loss, x0=np.array([k0, V0]), bounds=[(1e-6, 1.0), (1e-3, 1e6)])
    k_hat, V_hat = [float(x) for x in res.x]

    pred_test = simulate_conc_with_doses(t_test, dose_times, doses, k_hat, V_hat, C0=0.0, dt=0.5)
    rmse_test = float(np.sqrt(np.mean((pred_test - C_test) ** 2)))

    return {
        "t_obs": t_obs, "C_obs": C_obs,
        "dose_times": dose_times, "doses": doses,
        "k_hat": k_hat, "V_hat": V_hat,
        "rmse_test": rmse_test,
        "success": bool(res.success)
    }

# -------------------------
# UI
# -------------------------
st.title("Kinetika Quinidine — ODE + RK4")
st.write("Model: dC/dt = -kC, dan pada waktu dosis: C += Dose/V")

df = load_data()
subjects = sorted(df["Subject"].dropna().unique().astype(int).tolist())

subject_id = st.selectbox("Pilih Subject (studi kasus unik)", subjects, index=subjects.index(81) if 81 in subjects else 0)
df_sub = df[df["Subject"] == subject_id].copy()

fit = fit_params_for_subject(df_sub)
if fit is None:
    st.error("Subject ini tidak punya cukup data conc/dose untuk fitting. Pilih subject lain.")
    st.stop()

st.caption(
    f"Default (fitting): k={fit['k_hat']:.6f}, V={fit['V_hat']:.2f} | RMSE test={fit['rmse_test']:.4f} | success={fit['success']}"
)

k = st.slider("k (elimination rate)", 1e-6, 0.05, float(fit["k_hat"]), 1e-6, format="%.6f")
V = st.slider("V (effective volume)", 1e-3, 5000.0, float(fit["V_hat"]), 1.0)

C_sim = simulate_conc_with_doses(fit["t_obs"], fit["dose_times"], fit["doses"], k=k, V=V, C0=0.0, dt=0.5)
rmse_all = float(np.sqrt(np.mean((C_sim - fit["C_obs"]) ** 2)))
st.write(f"RMSE seluruh titik (slider saat ini): **{rmse_all:.4f}**")

fig = plt.figure()
plt.plot(fit["t_obs"], fit["C_obs"], "o", label="Data")
plt.plot(fit["t_obs"], C_sim, "-", label="Simulasi (RK4)")
for td in fit["dose_times"][:80]:
    plt.axvline(td, linewidth=0.4)
plt.title(f"Subject {subject_id}: Data vs Simulasi")
plt.xlabel("time")
plt.ylabel("conc")
plt.legend()
st.pyplot(fig)


