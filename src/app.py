from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

# Configure wide layout before rendering any Streamlit elements.
st.set_page_config(layout="wide")


# Load and cache cleaned telemetry and trained per-sector ML models once per server session.
@st.cache_resource
def read():
    path = Path(__file__).resolve().parent
    clean_data = pd.read_parquet(f"{path}/data/processed/clean_telemetry.parquet")
    ml_data = joblib.load(f"{path}/ml/sector_engineer.joblib")
    return (clean_data, ml_data)


# Unpack cached telemetry DataFrame and ML artifacts dictionary.
data_to_analysis, data_from_ml_engineer = read()

models = data_from_ml_engineer["models"]
X_sectors = data_from_ml_engineer["X_sectors"]
y = data_from_ml_engineer["y"]
corners = data_from_ml_engineer["corners"]
boundaries = data_from_ml_engineer["boundaries"]
best_lap = y.idxmin()

# Render page title and sidebar selector for choosing the lap to analyze.
st.title("Virtual Race Engineer — Monza Telemetry", text_alignment="center", icon="🏎️")
user_idx = st.sidebar.selectbox(
    "Select lap",
    y.index,
    format_func=(lambda x: f"Session {x[0]}, Lap {x[1]} — Time {y.loc[x]:.3f} s"),
)

# Filter segment-level telemetry for the selected lap and the personal-best reference lap.
u_lap = data_to_analysis[
    (data_to_analysis["session"] == user_idx[0])
    & (data_to_analysis["completedLaps"] == user_idx[1])
].copy()

b_lap = data_to_analysis[
    (data_to_analysis["session"] == best_lap[0])
    & (data_to_analysis["completedLaps"] == best_lap[1])
].copy()
# Predict per-sector time differences between the selected lap and the best lap.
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

# Plot horizontal bar chart of predicted time loss (red) or gain (green) across all 7 Monza sectors.
fig_time_diff = plt.figure(figsize=(10, 6))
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

plt.xlabel("Difference in time (s)")
plt.ylabel("Sector")
plt.tight_layout()
# Plot speed traces of the selected lap and best lap with detected corner zones shaded in red.
fig_speed_delta_diff = plt.figure(figsize=(10, 6))
sns.lineplot(
    x=b_lap["track_segment"],
    y=b_lap["speedKmh"],
    label="Best lap speed",
)
sns.lineplot(
    x=u_lap["track_segment"],
    y=u_lap["speedKmh"],
    label="Selected lap speed",
)
for s, e in corners:
    plt.axvspan(s, e, color="red", alpha=0.2)
plt.title("Speed profile comparison across Monza corners")
plt.xlabel("Track segment (0–999)")
plt.ylabel("Speed (km/h)")
plt.tight_layout()

# Align laps by track segment to compute and plot cumulative time delta in seconds.
u_lap = u_lap.set_index("track_segment")
b_lap = b_lap.set_index("track_segment")
delta = (u_lap["iCurrentTime"] - b_lap["iCurrentTime"]) / 1000
delta_fig = plt.figure(figsize=(10, 6))
sns.lineplot(delta, label="Time delta (s)")
plt.axhline(0, color="black", linestyle="--", linewidth=1)
for s, e in corners:
    plt.axvspan(s, e, color="red", alpha=0.2)
plt.title("Cumulative time delta vs. best lap")
plt.xlabel("Track segment (0–999)")
plt.ylabel("Time delta (s)")
plt.tight_layout()
# Build a feature comparison table for the sector where the driver lost the most time.
worst_i = int(np.argmax(loss_series.values))
cols_to_show = ["entry_speed", "exit_speed", "mean_gas", "mean_brake"]
best_col = f"Best lap (S{best_lap[0]}, L{best_lap[1]})"
user_col = f"Selected lap (S{user_idx[0]}, L{user_idx[1]})"
comp = pd.DataFrame(
    {
        best_col: X_sectors[worst_i].loc[best_lap, cols_to_show],
        user_col: X_sectors[worst_i].loc[user_idx, cols_to_show],
    }
)
# Display top-level KPI cards summarizing selected lap time, record delta, and worst sector.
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

# Organize sector analysis, telemetry diagnostics, and the Monza GPS speed map into tabs.
tab1, tab2, tab3 = st.tabs(
    ["Sector time difference", "Telemetry and diagnostics", "Track map"]
)
with tab1:
    st.subheader(
        "Time difference per sector (red = time loss, green = time gain vs. best lap)"
    )
    st.pyplot(fig_time_diff)
with tab2:
    st.subheader(
        "Sector with the largest time loss and telemetry comparison vs. best lap"
    )
    comp["Difference"] = comp[user_col] - comp[best_col]
    st.subheader(f"Worst sector: {names[worst_i]} (+{loss_series.iloc[worst_i]:.2f} s)")
    st.dataframe(comp.round(2))
    st.pyplot(fig_speed_delta_diff)
    st.pyplot(delta_fig)
with tab3:
    st.subheader("Monza track map colored by speed (km/h)")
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
