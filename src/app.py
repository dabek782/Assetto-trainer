from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

st.set_page_config(layout="wide")


@st.cache_resource
def read():
    path = Path(__file__).resolve().parent
    clean_data = pd.read_parquet(f"{path}/data/processed/clean_telemetry.parquet")
    ml_data = joblib.load(f"{path}/ml/sector_engineer.joblib")
    return (clean_data, ml_data)


data_to_analisys, data_from_ml_engineer = read()

models = data_from_ml_engineer["models"]
X_sectors = data_from_ml_engineer["X_sectors"]
y = data_from_ml_engineer["y"]
corners = data_from_ml_engineer["corners"]
boundaries = data_from_ml_engineer["boundaries"]
best_lap = y.idxmin()
st.title("Dashboard to laps", text_alignment="center", icon="🏎️")
user_idx = st.sidebar.selectbox(
    "Select lap",
    y.index,
    format_func=(lambda x: f"Session{x[0]} Lap {x[1]} ,Time {y.loc[x]:.3f} s "),
)
u_lap = data_to_analisys[
    (data_to_analisys["session"] == user_idx[0])
    & (data_to_analisys["completedLaps"] == user_idx[1])
].copy()
names = [
    "Rettifilo",
    "Curva Grande",
    "Roggia",
    "Lesmo 1",
    "Lesmo 2",
    "Ascari",
    "Parabolica",
]
losses = {}
for i, model in enumerate(models):
    best_row = X_sectors[i].loc[[best_lap]]
    user_row = X_sectors[i].loc[[user_idx]]
    pred_best = model.predict(best_row)[0]
    pred_user = model.predict(user_row)[0]
    losses[names[i]] = pred_user - pred_best

loss_series = pd.Series(losses)
colors = ["#fd2020" if val > 0 else "#49ff35" for val in loss_series.values]

fig = plt.figure(figsize=(10, 6))
sns.barplot(
    x=loss_series.values,
    y=loss_series.index,
    hue=loss_series.index,
    palette=colors,
    legend=False,
)

plt.axvline(0, color="black", linestyle="--", linewidth=1)
plt.title(
    f"Given user time ({y.loc[user_idx]:.3f} s) vs best laptime ({y.loc[best_lap]:.3f} s)"
)
plt.xlabel("Diffrence in time")
plt.ylabel("Sector")
plt.tight_layout()

worst_i = int(np.argmax(loss_series.values))
cols_to_show = ["entry_speed", "exit_speed", "mean_gas", "mean_brake"]
comp = pd.DataFrame(
    {
        f"Best laptime {best_lap}": X_sectors[worst_i].loc[best_lap, cols_to_show],
        f"User laptime {user_idx}": X_sectors[worst_i].loc[user_idx, cols_to_show],
    }
)
col1, col2, col3 = st.columns(
    3,
    border=True,
    wrap=True,
    vertical_alignment="center",
)
col1.metric(value=y.loc[user_idx], label="Chosen user lap", format="%.3fs")
col2.metric(
    value=y.loc[best_lap],
    label="Best lap",
    format="%.3fs",
    delta=y.loc[user_idx] - y.loc[best_lap],
    delta_color="inverse",
    delta_arrow="off",
)
col3.metric(
    label="Worst sector",
    value=(names[worst_i]),
    delta_color="inverse",
    delta=loss_series.iloc[worst_i],
    format="%.3fs",
    delta_arrow="off",
)

tab1, tab2, tab3 = st.tabs(
    ["Plot showing time diffrence", "Telemetry and data", "Track map"]
)
with tab1:
    tab1.subheader(
        "Time diffrence in all sectors red is loss green is gain in comparison to best lap"
    )
    st.pyplot(fig)
with tab2:
    tab2.subheader(
        "Table showing in which sector there is the biggest time lap and which variable is diffrent in comparison to best lap"
    )
    comp["Diffrence"] = (
        comp[f"User laptime {user_idx}"] - comp[f"Best laptime {best_lap}"]
    )
    st.subheader(
        f" Sector with the worst time: {names[worst_i]} (+{loss_series.iloc[worst_i]:.2f} s)"
    )
    st.dataframe(comp.round(2))
with tab3:
    tab3.subheader("Track map")
    fig = plt.figure(figsize=(12, 8))
    u_lap["speedCategory"] = pd.cut(
        u_lap["speedKmh"],
        bins=[40, 80, 120, 160, 200, 240, 280],
        labels=["40-80", "80-120", "120-160", "160-200", "200-240", "240-280"],
    )
    custom_palette = {
        "40-80": "#3aa8ff",
        "80-120": "#49ff35",
        "120-160": "#f3ff26",
        "160-200": "#ffab22",
        "200-240": "#fd2020",
        "240-280": "#8b00ff",
    }
    sns.scatterplot(
        u_lap,
        x="carCoordinates_z",
        y="carCoordinates_x",
        hue=u_lap["speedCategory"],
        palette=custom_palette,
        edgecolor=None,
    )
    plt.axis("equal")
    st.pyplot(fig)
