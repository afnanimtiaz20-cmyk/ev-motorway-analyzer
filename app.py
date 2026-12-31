import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
import os

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="EV Motorway Energy Consumption & Range Analyzer",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Hide sidebar completely & apply warm light brown / beige theme styling
st.markdown("""
<style>
    [data-testid="collapsedControl"] { display: none; }
    section[data-testid="stSidebar"] { display: none; }
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; max-width: 1200px; }
    .metric-card {
        background-color: #EFE5D8;
        border: 1px solid #D4C1AA;
        border-radius: 10px;
        padding: 16px;
        text-align: center;
        margin-bottom: 10px;
    }
    .metric-val { font-size: 1.6rem; font-weight: 700; color: #3B281A; }
    .metric-lbl { font-size: 0.85rem; color: #6B4F3A; margin-bottom: 4px; }
    .status-ok {
        background-color: #DCFCE7; color: #166534; padding: 14px;
        border-radius: 8px; border: 1px solid #86EFAC; font-weight: 600;
    }
    .status-fail {
        background-color: #FEE2E2; color: #991B1B; padding: 14px;
        border-radius: 8px; border: 1px solid #FCA5A5; font-weight: 600;
    }
    .ref-card {
        background-color: #EFE5D8;
        border-left: 4px solid #8B5E3C;
        border-radius: 6px;
        padding: 14px 18px;
        margin-bottom: 12px;
        color: #3B281A;
    }
    .car-showcase-card {
        background-color: #EFE5D8;
        border: 1px solid #D4C1AA;
        border-radius: 12px;
        padding: 16px;
        text-align: center;
        color: #3B281A;
        margin-bottom: 12px;
    }
</style>
""", unsafe_allow_html=True)

# ---------------- VEHICLE DATASET (2 CARS ONLY) ----------------
EV_DATASET = {
    "Hyundai IONIQ 6 (Long Range RWD)": {"mass": 1910, "cap": 74.0, "cd": 0.21, "af": 2.30, "fr": 0.010, "img": "car1.png"},
    "MG ZS EV (Long Range)":            {"mass": 1620, "cap": 68.3, "cd": 0.28, "af": 2.50, "fr": 0.012, "img": "car2.png"},
}

MODES = {"Eco": 60, "Normal": 80, "Sport": 100}  # km/h from PBL PDF

# ---------------- PHYSICS MODEL (Wang et al. 2018 Adaptation) ----------------
def run_ev_physics(ev_name, speed_kmh, wind_ms, load_kg, soc_init, soc_min, dist_km, max_time_h, heating_on):
    spec = EV_DATASET[ev_name]
    g = 9.81
    rho = 1.2
    eta = 0.95
    p_aux = 1000.0 if heating_on else 210.0  # W

    m_total = spec["mass"] + load_kg
    v_ms = speed_kmh / 3.6

    f_r = spec["fr"] * m_total * g
    v_rel = max(0.0, v_ms - wind_ms)
    f_aero = 0.5 * rho * spec["cd"] * spec["af"] * (v_rel ** 2)

    p_bat_w = ((f_r + f_aero) * v_ms) / eta + p_aux
    p_bat_kw = p_bat_w / 1000.0

    t_hours = dist_km / speed_kmh
    e_trip = (p_bat_w * t_hours) / 1000.0
    e_100 = (e_trip / dist_km) * 100.0 if dist_km > 0 else 0.0

    c_b = spec["cap"]
    e_avail = c_b * (soc_init / 100.0)
    est_range = (e_avail / e_100) * 100.0 if e_100 > 0 else 0.0
    usable_range = (c_b * (soc_init - soc_min)) / e_100 if e_100 > 0 else 0.0
    soc_final = soc_init - (e_trip / c_b) * 100.0

    soc_ok = soc_final >= soc_min
    time_ok = t_hours <= max_time_h
    feasible = soc_ok and time_ok

    return {
        "ev": ev_name,
        "speed_kmh": speed_kmh,
        "f_r": f_r,
        "f_aero": f_aero,
        "p_bat_kw": p_bat_kw,
        "e_100": e_100,
        "e_trip": e_trip,
        "est_range": est_range,
        "usable_range": usable_range,
        "t_hours": t_hours,
        "soc_final": soc_final,
        "soc_ok": soc_ok,
        "time_ok": time_ok,
        "feasible": feasible,
        "p_aux": p_aux
    }

# ---------------- SESSION STATE DEFAULTS ----------------
DEFAULTS = {
    "section": "HOME",
    "calculated": False,
    "ev_primary": "Hyundai IONIQ 6 (Long Range RWD)",
    "ev_secondary": "MG ZS EV (Long Range)",
    "mode": "Normal",
    "distance": 250.0,
    "load_kg": 150.0,
    "max_time": 4.0,
    "soc_init": 80,
    "soc_min": 10,
    "wind_ms": 0.0,
    "heating": False,
}

for k, v in DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v

def reset_defaults():
    for k, v in DEFAULTS.items():
        if k != "section":
            st.session_state[k] = v

# ---------------- HEADER WITH TWO LOGOS ----------------
col_l, col_m, col_r = st.columns([1.2, 5.6, 1.2])
with col_l:
    if os.path.exists("logo1.png"):
        st.image("logo1.png", use_container_width=True)
    else:
        st.markdown("<div style='border:1px dashed #94A3B8; padding:12px; text-align:center; border-radius:6px; color:#6B4F3A; font-size:12px;'>Add logo1.png</div>", unsafe_allow_html=True)

with col_m:
    st.markdown("<h2 style='text-align:center; margin-bottom:0px; color:#3B281A;'>EV Motorway Energy Consumption & Range Analyzer</h2>", unsafe_allow_html=True)
    st.markdown("<p style='text-align:center; color:#6B4F3A; margin-top:4px;'>Department of Automotive Engineering, UET Lahore — PBL ICP 2026</p>", unsafe_allow_html=True)

with col_r:
    if os.path.exists("logo2.png"):
        st.image("logo2.png", use_container_width=True)
    else:
        st.markdown("<div style='border:1px dashed #94A3B8; padding:12px; text-align:center; border-radius:6px; color:#6B4F3A; font-size:12px;'>Add logo2.png</div>", unsafe_allow_html=True)

# Step Progress Indicator (shown on all slides except HOME for a clean landing screen)
if st.session_state.section != "HOME":
    steps = ["HOME", "A", "B", "C", "D", "E"]
    labels = {
        "HOME": "🏠 Overview",
        "A": "Section A: Inputs",
        "B": "Section B: Results",
        "C": "Section C: Graphs",
        "D": "Section D: Recommendation",
        "E": "References"
    }
    nav_cols = st.columns(6)
    for i, s in enumerate(steps):
        is_active = (st.session_state.section == s)
        with nav_cols[i]:
            if st.button(labels[s], key=f"nav_{s}", use_container_width=True, type="primary" if is_active else "secondary"):
                if s in ["B", "C", "D"] and not st.session_state.calculated:
                    st.warning("Please click 'Calculate & Go to Section B' first.")
                else:
                    st.session_state.section = s
                    st.rerun()

st.markdown("---")

# ==============================================================================
# SLIDE 0: HOME / WELCOME SCREEN (2 CARS + START SIMULATION BUTTON)
# ==============================================================================
if st.session_state.section == "HOME":
    st.markdown("<h3 style='text-align:center; color:#3B281A;'>Selected Electric Vehicles for Simulation</h3>", unsafe_allow_html=True)
    st.markdown("<p style='text-align:center; color:#6B4F3A; margin-bottom:24px;'>Compare motorway energy consumption, driving range, and battery SOC across two real-world EVs.</p>", unsafe_allow_html=True)

    pic1, pic2 = st.columns(2)
    car_list = list(EV_DATASET.items())

    for col, (car_name, car_spec) in zip([pic1, pic2], car_list):
        with col:
            if os.path.exists(car_spec["img"]):
                st.image(car_spec["img"], use_container_width=True)
            else:
                st.markdown(
                    f"<div style='border:2px dashed #B08968; border-radius:10px; padding:60px 20px; text-align:center; color:#6B4F3A;'>"
                    f"Upload <strong><code>{car_spec['img']}</code></strong> to GitHub to display photo</div>",
                    unsafe_allow_html=True
                )
            st.markdown(
                f"<div class='car-showcase-card'>"
                f"<h4 style='margin:0; color:#3B281A;'>{car_name}</h4>"
                f"<p style='margin:6px 0 0 0; font-size:0.9rem; color:#6B4F3A;'>"
                f"Battery: <strong>{car_spec['cap']} kWh</strong> &nbsp;|&nbsp; "
                f"Mass: <strong>{car_spec['mass']} kg</strong> &nbsp;|&nbsp; "
                f"Drag (Cd): <strong>{car_spec['cd']}</strong></p>"
                f"</div>",
                unsafe_allow_html=True
            )

    st.markdown("<br>", unsafe_allow_html=True)
    _, btn_col, _ = st.columns([1.5, 2, 1.5])
    with btn_col:
        if st.button("🚀 Start Simulation ➡️", type="primary", use_container_width=True):
            st.session_state.section = "A"
            st.rerun()

# ==============================================================================
# SECTION A: VEHICLE AND OPERATING INPUTS
# ==============================================================================
elif st.session_state.section == "A":
    st.subheader("Section A: Vehicle Selection & Operating Inputs")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**1. Electric Vehicle Selection**")
        ev_names = list(EV_DATASET.keys())
        ev_primary = st.selectbox("Primary EV Model (Analyze)", ev_names, index=ev_names.index(st.session_state.ev_primary))
        ev_secondary = ev_names[1] if ev_primary == ev_names[0] else ev_names[0]
        st.caption(f"Comparison EV Model: **{ev_secondary}**")

        spec = EV_DATASET[ev_primary]
        st.markdown("**Selected Vehicle Specifications**")
        sc1, sc2 = st.columns(2)
        sc1.metric("Battery Capacity", f"{spec['cap']} kWh")
        sc2.metric("Curb Mass", f"{spec['mass']} kg")
        sc3, sc4 = st.columns(2)
        sc3.metric("Drag Coeff. (Cd)", f"{spec['cd']}")
        sc4.metric("Frontal Area", f"{spec['af']} m²")

        mode = st.radio(
            "2. Driving Mode (Constant Speed)",
            options=list(MODES.keys()),
            index=list(MODES.keys()).index(st.session_state.mode),
            format_func=lambda m: f"{m} ({MODES[m]} km/h)",
            horizontal=True
        )
        heating = st.checkbox("Cabin Heating System ON (Auxiliary Power: 1000 W instead of 210 W)", value=st.session_state.heating)

    with c2:
        st.markdown("**3. Journey & Loading Parameters**")
        distance = st.number_input("Journey Distance (km)", min_value=10.0, max_value=1000.0, value=float(st.session_state.distance), step=10.0)
        load_kg = st.number_input("Passenger & Luggage Mass (kg)", min_value=0.0, max_value=600.0, value=float(st.session_state.load_kg), step=25.0)
        max_time = st.number_input("Maximum Allowed Journey Time (hours)", min_value=0.5, max_value=15.0, value=float(st.session_state.max_time), step=0.5)

        st.markdown("**4. Battery & Environmental Sliders**")
        soc_init = st.slider("Initial Battery SOC (%)", min_value=10, max_value=100, value=int(st.session_state.soc_init))
        soc_min = st.slider("Minimum Arrival SOC (%)", min_value=5, max_value=50, value=int(st.session_state.soc_min))
        wind_ms = st.slider("Longitudinal Wind Speed (m/s)  [+ Tailwind | − Headwind]", min_value=-15.0, max_value=15.0, value=float(st.session_state.wind_ms), step=1.0)

    st.markdown("<br>", unsafe_allow_html=True)
    btn1, btn2, btn3 = st.columns([1.2, 1.5, 1.5])
    with btn1:
        if st.button("🔄 Reset Defaults", use_container_width=True):
            reset_defaults()
            st.rerun()
    with btn2:
        if st.button("🧮 Calculate & Go to Section B", type="primary", use_container_width=True):
            st.session_state.ev_primary = ev_primary
            st.session_state.ev_secondary = ev_secondary
            st.session_state.mode = mode
            st.session_state.distance = distance
            st.session_state.load_kg = load_kg
            st.session_state.max_time = max_time
            st.session_state.soc_init = soc_init
            st.session_state.soc_min = soc_min
            st.session_state.wind_ms = wind_ms
            st.session_state.heating = heating
            st.session_state.calculated = True
            st.session_state.section = "B"
            st.rerun()
    with btn3:
        if st.button("Next Section (B) ➡️", use_container_width=True, disabled=not st.session_state.calculated):
            st.session_state.section = "B"
            st.rerun()

# ==============================================================================
# SECTION B: ENERGY CALCULATION RESULTS
# ==============================================================================
elif st.session_state.section == "B":
    res = run_ev_physics(
        st.session_state.ev_primary,
        MODES[st.session_state.mode],
        st.session_state.wind_ms,
        st.session_state.load_kg,
        st.session_state.soc_init,
        st.session_state.soc_min,
        st.session_state.distance,
        st.session_state.max_time,
        st.session_state.heating
    )

    st.subheader(f"Section B: Energy Calculation Results — {st.session_state.ev_primary} ({st.session_state.mode} Mode)")

    if res["feasible"]:
        st.markdown(
            f"<div class='status-ok'>✅ FEASIBLE: Trip satisfies both minimum SOC ({res['soc_final']:.1f}% ≥ {st.session_state.soc_min}%) "
            f"and maximum journey time ({res['t_hours']:.2f} h ≤ {st.session_state.max_time:.2f} h).</div>",
            unsafe_allow_html=True
        )
    else:
        reasons = []
        if not res["soc_ok"]:
            reasons.append(f"Final SOC ({res['soc_final']:.1f}%) is below minimum ({st.session_state.soc_min}%)")
        if not res["time_ok"]:
            reasons.append(f"Journey time ({res['t_hours']:.2f} h) exceeds max allowed ({st.session_state.max_time:.2f} h)")
        st.markdown(
            f"<div class='status-fail'>❌ NOT FEASIBLE: {'; '.join(reasons)}.</div>",
            unsafe_allow_html=True
        )

    st.markdown("<br>", unsafe_allow_html=True)

    def card(col, label, value):
        col.markdown(f"<div class='metric-card'><div class='metric-lbl'>{label}</div><div class='metric-val'>{value}</div></div>", unsafe_allow_html=True)

    r1c1, r1c2, r1c3, r1c4 = st.columns(4)
    card(r1c1, "Rolling Resistance (F_r)", f"{res['f_r']:.1f} N")
    card(r1c2, "Aerodynamic Drag (F_aero)", f"{res['f_aero']:.1f} N")
    card(r1c3, "Required Battery Power", f"{res['p_bat_kw']:.2f} kW")
    card(r1c4, "Energy Consumption", f"{res['e_100']:.2f} kWh/100km")

    r2c1, r2c2, r2c3, r2c4 = st.columns(4)
    card(r2c1, "Total Journey Energy", f"{res['e_trip']:.2f} kWh")
    card(r2c2, "Estimated Total Range", f"{res['est_range']:.1f} km")
    card(r2c3, "Journey Time", f"{res['t_hours']:.2f} hrs")
    card(r2c4, "Remaining Battery SOC", f"{max(0.0, res['soc_final']):.1f} %" if res['soc_final'] >= 0 else f"Depleted ({res['soc_final']:.1f}%)")

    st.info(f"**Usable Range (down to {st.session_state.soc_min}% SOC):** {res['usable_range']:.1f} km  |  **Aux Power:** {res['p_aux']:.0f} W  |  **Wind:** {st.session_state.wind_ms:+.1f} m/s")

    st.markdown("<br>", unsafe_allow_html=True)
    b1, b2 = st.columns(2)
    with b1:
        if st.button("⬅️ Back to Section A (Inputs)", use_container_width=True):
            st.session_state.section = "A"
            st.rerun()
    with b2:
        if st.button("Next Section: C (Interactive Graphs) ➡️", type="primary", use_container_width=True):
            st.session_state.section = "C"
            st.rerun()

# ==============================================================================
# SECTION C: INTERACTIVE VISUALIZATIONS
# ==============================================================================
elif st.session_state.section == "C":
    st.subheader("Section C: Interactive Data Visualizations")

    speeds = np.linspace(40, 140, 51)
    rows_speed = []
    for sp in speeds:
        r = run_ev_physics(
            st.session_state.ev_primary, sp, st.session_state.wind_ms,
            st.session_state.load_kg, st.session_state.soc_init,
            st.session_state.soc_min, st.session_state.distance,
            st.session_state.max_time, st.session_state.heating
        )
        rows_speed.append({"Speed (km/h)": sp, "Energy (kWh/100km)": r["e_100"], "Range (km)": r["est_range"]})
    df_speed = pd.DataFrame(rows_speed)

    g1, g2 = st.columns(2)
    with g1:
        fig1 = px.line(df_speed, x="Speed (km/h)", y="Energy (kWh/100km)", title="Energy Consumption vs. Speed", color_discrete_sequence=["#8B5E3C"])
        fig1.update_layout(template="plotly_white", paper_bgcolor="#F5EFE6", plot_bgcolor="#F5EFE6")
        st.plotly_chart(fig1, use_container_width=True)
    with g2:
        fig2 = px.line(df_speed, x="Speed (km/h)", y="Range (km)", title="Estimated Driving Range vs. Speed", color_discrete_sequence=["#059669"])
        fig2.update_layout(template="plotly_white", paper_bgcolor="#F5EFE6", plot_bgcolor="#F5EFE6")
        st.plotly_chart(fig2, use_container_width=True)

    dists = np.linspace(0, st.session_state.distance, 40)
    soc_rows = []
    for m_name, m_sp in MODES.items():
        r = run_ev_physics(
            st.session_state.ev_primary, m_sp, st.session_state.wind_ms,
            st.session_state.load_kg, st.session_state.soc_init,
            st.session_state.soc_min, st.session_state.distance,
            st.session_state.max_time, st.session_state.heating
        )
        for d in dists:
            e_used = (r["e_100"] / 100.0) * d
            soc_at_d = st.session_state.soc_init - (e_used / EV_DATASET[st.session_state.ev_primary]["cap"]) * 100.0
            soc_rows.append({"Distance (km)": d, "SOC (%)": max(0.0, soc_at_d), "Mode": m_name})
    df_soc = pd.DataFrame(soc_rows)

    g3, g4 = st.columns(2)
    with g3:
        fig3 = px.line(df_soc, x="Distance (km)", y="SOC (%)", color="Mode", title="Battery SOC Depletion vs. Distance")
        fig3.add_hline(y=st.session_state.soc_min, line_dash="dash", line_color="red", annotation_text=f"Min SOC ({st.session_state.soc_min}%)")
        fig3.update_layout(template="plotly_white", paper_bgcolor="#F5EFE6", plot_bgcolor="#F5EFE6")
        st.plotly_chart(fig3, use_container_width=True)

    with g4:
        mode_comp = []
        for m_name, m_sp in MODES.items():
            r = run_ev_physics(
                st.session_state.ev_primary, m_sp, st.session_state.wind_ms,
                st.session_state.load_kg, st.session_state.soc_init,
                st.session_state.soc_min, st.session_state.distance,
                st.session_state.max_time, st.session_state.heating
            )
            mode_comp.append({"Mode": m_name, "Metric": "Energy (kWh/100km)", "Value": r["e_100"]})
            mode_comp.append({"Mode": m_name, "Metric": "Trip Energy (kWh)", "Value": r["e_trip"]})
            mode_comp.append({"Mode": m_name, "Metric": "Final SOC (%)", "Value": max(0.0, r["soc_final"])})
        fig4 = px.bar(pd.DataFrame(mode_comp), x="Mode", y="Value", color="Metric", barmode="group", title="Eco vs. Normal vs. Sport Comparison")
        fig4.update_layout(template="plotly_white", paper_bgcolor="#F5EFE6", plot_bgcolor="#F5EFE6")
        st.plotly_chart(fig4, use_container_width=True)

    veh_rows = []
    for v_name in list(EV_DATASET.keys()):
        r = run_ev_physics(
            v_name, MODES[st.session_state.mode], st.session_state.wind_ms,
            st.session_state.load_kg, st.session_state.soc_init,
            st.session_state.soc_min, st.session_state.distance,
            st.session_state.max_time, st.session_state.heating
        )
        veh_rows.append({"Vehicle": v_name, "Range (km)": r["est_range"], "Energy (kWh/100km)": r["e_100"]})
    fig5 = px.bar(pd.DataFrame(veh_rows), x="Vehicle", y="Range (km)", color="Vehicle", title=f"Vehicle Range Comparison ({st.session_state.mode} Mode)", color_discrete_sequence=["#8B5E3C", "#B08968"])
    fig5.update_layout(template="plotly_white", showlegend=False, paper_bgcolor="#F5EFE6", plot_bgcolor="#F5EFE6")
    st.plotly_chart(fig5, use_container_width=True)

    st.markdown("<br>", unsafe_allow_html=True)
    b1, b2 = st.columns(2)
    with b1:
        if st.button("⬅️ Back to Section B (Results)", use_container_width=True):
            st.session_state.section = "B"
            st.rerun()
    with b2:
        if st.button("Next Section: D (Engineering Recommendation) ➡️", type="primary", use_container_width=True):
            st.session_state.section = "D"
            st.rerun()

# ==============================================================================
# SECTION D: SCENARIO COMPARISON & RECOMMENDATION
# ==============================================================================
elif st.session_state.section == "D":
    st.subheader("Section D: Scenario Comparison & Engineering Recommendation")

    scenarios = []
    for v_name in list(EV_DATASET.keys()):
        for w_lbl, w_val in [("No Wind (0 m/s)", 0.0), ("Headwind (-5 m/s)", -5.0)]:
            for m_name, m_sp in MODES.items():
                r = run_ev_physics(
                    v_name, m_sp, w_val, st.session_state.load_kg,
                    st.session_state.soc_init, st.session_state.soc_min,
                    st.session_state.distance, st.session_state.max_time,
                    st.session_state.heating
                )
                scenarios.append({
                    "Vehicle": v_name,
                    "Wind": w_lbl,
                    "Mode": m_name,
                    "Speed (km/h)": m_sp,
                    "Energy (kWh/100km)": round(r["e_100"], 2),
                    "Trip Energy (kWh)": round(r["e_trip"], 2),
                    "Time (hrs)": round(r["t_hours"], 2),
                    "Final SOC (%)": round(r["soc_final"], 1),
                    "Feasible": "✅ Yes" if r["feasible"] else "❌ No",
                    "feasible_bool": r["feasible"]
                })
    df_scen = pd.DataFrame(scenarios)
    st.dataframe(df_scen.drop(columns=["feasible_bool"]), use_container_width=True)

    cur_eval = []
    for m_name, m_sp in MODES.items():
        r = run_ev_physics(
            st.session_state.ev_primary, m_sp, st.session_state.wind_ms,
            st.session_state.load_kg, st.session_state.soc_init,
            st.session_state.soc_min, st.session_state.distance,
            st.session_state.max_time, st.session_state.heating
        )
        cur_eval.append((m_name, r))

    feasible_modes = [(m, r) for m, r in cur_eval if r["feasible"]]
    st.markdown("### Recommended Driving Strategy")
    if feasible_modes:
        best_mode, best_r = min(feasible_modes, key=lambda x: x[1]["e_trip"])
        st.success(
            f"**Recommended Mode for {st.session_state.ev_primary}:** **{best_mode} Mode ({best_r['speed_kmh']} km/h)**\n\n"
            f"* **Lowest Trip Energy:** {best_r['e_trip']:.2f} kWh ({best_r['e_100']:.2f} kWh/100km)\n"
            f"* **Journey Time:** {best_r['t_hours']:.2f} hrs (within your {st.session_state.max_time:.2f} hr limit)\n"
            f"* **Arrival SOC:** {best_r['soc_final']:.1f}% (above your {st.session_state.soc_min}% safety threshold)"
        )
    else:
        st.error(
            f"**No mode is feasible** for **{st.session_state.ev_primary}** under the current constraints "
            f"(Distance: {st.session_state.distance} km, Max Time: {st.session_state.max_time} hrs, "
            f"Initial SOC: {st.session_state.soc_init}%, Min SOC: {st.session_state.soc_min}%)."
        )

    st.markdown("<br>", unsafe_allow_html=True)
    b1, b2, b3 = st.columns(3)
    with b1:
        if st.button("⬅️ Back to Section C (Graphs)", use_container_width=True):
            st.session_state.section = "C"
            st.rerun()
    with b2:
        if st.button("📚 Next: References Page ➡️", type="primary", use_container_width=True):
            st.session_state.section = "E"
            st.rerun()
    with b3:
        if st.button("🔁 Start Over (Overview)", use_container_width=True):
            st.session_state.section = "HOME"
            st.rerun()

# ==============================================================================
# SECTION E: REFERENCES
# ==============================================================================
elif st.session_state.section == "E":
    st.subheader("References & Technical Sources")
    st.markdown("The physics model, vehicle dynamics equations, and electric vehicle parameters used in this application are based on the following peer-reviewed publications and official vehicle specifications:")

    references = [
        {
            "title": "1. Primary Motorway Energy Consumption Model",
            "citation": "Wang, J., Besselink, I., & Nijmeijer, H. (2018). Battery electric vehicle energy consumption prediction for a trip based on route information. Proceedings of the Institution of Mechanical Engineers, Part D: Journal of Automobile Engineering, 232(11), 1528–1542.",
            "link": "https://doi.org/10.1177/0954407017729938",
            "note": "Primary source for the rolling resistance, aerodynamic drag, and trip energy prediction equations adapted in this PBL."
        },
        {
            "title": "2. Electric Vehicle Road-Load & Rolling Resistance Modelling",
            "citation": "Wang, J., Besselink, I., & Nijmeijer, H. (2015). Electric vehicle energy consumption modelling and prediction based on road information. World Electric Vehicle Journal, 7(4), 634–645.",
            "link": "https://www.researchgate.net/publication/323522522_Electric_Vehicle_Energy_Consumption_Modelling_and_Prediction_Based_on_Road_Information",
            "note": "Coast-down validation and rolling resistance coefficients for smooth asphalt highway driving."
        },
        {
            "title": "3. Online EV Energy Consumption Prediction",
            "citation": "Wang, J., Besselink, I., & Nijmeijer, H. (2016). Online prediction of battery electric vehicle energy consumption. World Electric Vehicle Journal, 8(1), 213–224.",
            "link": "https://traffic2.fpz.hr/index.php/PROMTT/article/view/202",
            "note": "Supports the analysis of vehicle mass, rolling resistance, and driving mode effects on battery SOC."
        },
        {
            "title": "4. Hyundai IONIQ 6 Long Range 2WD Specifications",
            "citation": "EV Database / EVKX.net — Hyundai IONIQ 6 Long Range RWD (MY23-25) (Curb weight: 1,910 kg, Usable battery: 74.0 kWh, Drag coefficient Cd: 0.21).",
            "link": "https://ev-database.org/car/1718/Hyundai-IONIQ-6-Long-Range-2WD",
            "note": "Vehicle specifications used in the physics simulation."
        },
        {
            "title": "5. MG ZS EV Long Range Specifications",
            "citation": "EV Database — MG ZS EV Long Range (2021-2025) (Usable battery: 68.3 kWh, Nominal capacity: 72.6 kWh).",
            "link": "https://ev-database.org/car/1541/MG-ZS-EV-Long-Range",
            "note": "Vehicle specifications used in the physics simulation."
        }
    ]

    for ref in references:
        st.markdown(f"""
        <div class="ref-card">
            <strong>{ref['title']}</strong><br>
            <span>{ref['citation']}</span><br>
            <small><em>Note: {ref['note']}</em></small><br>
            <a href="{ref['link']}" target="_blank" style="color:#8B5E3C; font-weight:600;">Open Source ↗</a>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    b1, b2 = st.columns(2)
    with b1:
        if st.button("⬅️ Back to Section D (Recommendation)", use_container_width=True):
            st.session_state.section = "D"
            st.rerun()
    with b2:
        if st.button("🔁 Start Over (Overview)", type="primary", use_container_width=True):
            st.session_state.section = "HOME"
            st.rerun()
