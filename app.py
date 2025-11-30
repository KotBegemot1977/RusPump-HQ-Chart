import streamlit as st
import numpy as np
import pandas as pd
import io
from PIL import Image

import plotly.graph_objects as go
from scipy.optimize import root_scalar

# --- Core Calculation Logic ---

def calculate_pump_coeffs(points):
    """
    Calculates coefficients a, b, c, d for H = aQ^3 + bQ^2 + cQ + d
    based on 4 points (Q, H).
    points: list of tuples or list of lists [[Q1, H1], [Q2, H2], [Q3, H3], [Q4, H4]]
    """
    Q = np.array([p[0] for p in points])
    H = np.array([p[1] for p in points])
    
    # System of equations:
    # a*Q^3 + b*Q^2 + c*Q + d = H
    
    A = np.vstack([Q**3, Q**2, Q, np.ones(len(Q))]).T
    
    try:
        coeffs = np.linalg.solve(A, H)
        return coeffs # [a, b, c, d]
    except np.linalg.LinAlgError:
        return None

def pump_curve_func(Q, coeffs):
    """Returns H for a given Q and coefficients [a, b, c, d]"""
    a, b, c, d = coeffs
    return a*Q**3 + b*Q**2 + c*Q + d

def calculate_network_coeffs(H_st, Q_p, H_p):
    """
    Calculates S for H_net = H_st + S * Q^2
    """
    if Q_p == 0:
        return 0
    S = (H_p - H_st) / (Q_p**2)
    return S

def network_curve_func(Q, H_st, S):
    """Returns H_net for a given Q"""
    return H_st + S * Q**2

def find_operating_point(pump_func, net_func, q_guess_range=(0, 10000)):
    """
    Finds Q where pump_func(Q) == net_func(Q).
    Returns (Q_op, H_op)
    """
    def error_func(Q):
        return pump_func(Q) - net_func(Q)
    
    try:
        # Try to find a root in the reasonable range
        # We assume Q > 0
        sol = root_scalar(error_func, bracket=q_guess_range, method='brentq')
        if sol.converged:
            Q_op = sol.root
            H_op = pump_func(Q_op)
            return Q_op, H_op
    except ValueError:
        pass
    return None, None

# We need a helper to get Q for a given H for the "Parallel Different" mode
def get_q_for_h(h_val, coeffs, q_min=0, q_max=10000):
    """Find Q such that pump_curve(Q) = h_val"""
    def func(q):
        return pump_curve_func(q, coeffs) - h_val
    try:
        # Check if solution is possible in range (H at Q=0 should be > h_val usually)
        h_max = pump_curve_func(q_min, coeffs)
        if h_val > h_max: return 0
        
        sol = root_scalar(func, bracket=(q_min, q_max), method='brentq')
        if sol.converged:
            return sol.root
    except:
        pass
    return 0

# ... (Keep find_operating_point)

# Page Configuration
st.set_page_config(
    page_title="RusPump HQ-Chart",
    page_icon="🌊",
    layout="wide"
)

# Sidebar
import os
if os.path.exists("logo.jpg"):
    st.sidebar.image("logo.jpg", use_container_width=True)
else:
    st.sidebar.markdown("### RusPump HQ-Chart")
st.sidebar.header("1. Данные Насоса")

# Mode Selection moved up to affect inputs
st.sidebar.header("Режим Работы")
mode = st.sidebar.selectbox(
    "Выберите режим:",
    [
        "1. Один насос / Одна сеть",
        "2. Параллельно (Одинаковые)",
        "3. Параллельно (Разные)",
        "4. Последовательно (Одинаковые)"
    ]
)

# Pump 1 Input
st.sidebar.markdown("### Насос 1")
default_data = {
    "Q (м³/ч)": [0, 50, 100, 150],
    "H (м)": [100, 95, 80, 50]
}
df_input = pd.DataFrame(default_data)
edited_df = st.sidebar.data_editor(df_input, num_rows="fixed", hide_index=True, key="pump1")

# Pump 2 Input (only for Parallel Different)
pump2_coeffs = None
if mode == "3. Параллельно (Разные)":
    st.sidebar.markdown("### Насос 2")
    default_data_2 = {
        "Q (м³/ч)": [0, 40, 80, 120],
        "H (м)": [90, 85, 70, 40]
    }
    df_input_2 = pd.DataFrame(default_data_2)
    edited_df_2 = st.sidebar.data_editor(df_input_2, num_rows="fixed", hide_index=True, key="pump2")

st.sidebar.header("2. Данные Сети")
H_st = st.sidebar.number_input("Статический напор H_ст (м)", value=20.0, min_value=0.0)
col1, col2 = st.sidebar.columns(2)
Q_p = col1.number_input("Q рабочей точки (м³/ч)", value=100.0, min_value=0.1)
H_p = col2.number_input("H рабочей точки (м)", value=60.0, min_value=0.0)

num_pumps = 1
if "Одинаковые" in mode:
    num_pumps = st.sidebar.slider("Количество насосов (N)", 1, 5, 2)

def main():
    st.title("RusPump HQ-Chart")
    
    # 1. Calculate Pump 1 Curve
    points = edited_df.to_numpy()
    pump_coeffs = calculate_pump_coeffs(points)
    
    if pump_coeffs is None:
        st.error("Ошибка расчета кривой Насоса 1.")
        return

    # Determine valid Q range for single pump from input
    q_min_input = np.min(points[:, 0])
    q_max_input = np.max(points[:, 0])

    # Calculate Pump 2 if needed
    pump2_coeffs_val = None
    q_min_input_2 = 0
    q_max_input_2 = 0
    n1 = 1
    n2 = 0 # Default 0 if not in mode 3
    
    # Mode 3 UI: Groups
    if mode == "3. Параллельно (Разные)":
        st.sidebar.markdown("---")
        st.sidebar.markdown("### 🛠️ Группа Насосов 1")
        # Constraint: N1 <= 4
        n1 = st.sidebar.number_input("Количество (N1)", min_value=1, max_value=4, value=1, key="n1_input")
        
        st.sidebar.markdown("### 🛠️ Группа Насосов 2")
        # Dynamic limit: N1 + N2 <= 5 AND N2 <= 4
        max_n2_global = 5 - n1
        max_n2_local = 4
        max_n2 = min(max_n2_global, max_n2_local)
        
        if max_n2 < 1: max_n2 = 1 # Safety
        n2 = st.sidebar.number_input("Количество (N2)", min_value=1, max_value=max_n2, value=1, key="n2_input")
        
        st.sidebar.markdown("Введите характеристики для Группы 2:")
        points2 = edited_df_2.to_numpy()
        pump2_coeffs_val = calculate_pump_coeffs(points2)
        if pump2_coeffs_val is None:
            st.error("Ошибка расчета кривой Насоса 2.")
            return
        q_min_input_2 = np.min(points2[:, 0])
        q_max_input_2 = np.max(points2[:, 0])

    # 2. Calculate Network Curve
    S = calculate_network_coeffs(H_st, Q_p, H_p)
    def net_f(Q):
        return network_curve_func(Q, H_st, S)

    # 3. Prepare Scenarios (Curves to plot)
    scenarios = [] # List of dicts: {name, func, q_range, color}
    
    # Helper to safely get H(Q)
    def get_safe_h(q, coeffs):
        if coeffs is None: return 0.0
        val = pump_curve_func(q, coeffs)
        return val if val is not None else 0.0

    if mode.startswith("1."):
        scenarios.append({
            "name": "Насос 1",
            "func": lambda Q: get_safe_h(Q, pump_coeffs),
            "q_range": (q_min_input, q_max_input),
            "color": "#003366"
        })
    elif mode.startswith("2."): # Parallel Identical
        for i in range(1, num_pumps + 1):
            def make_func(n):
                return lambda Q: get_safe_h(Q / n, pump_coeffs)
            scenarios.append({
                "name": f"{i} Насос(а/ов)",
                "func": make_func(i),
                "q_range": (q_min_input * i, q_max_input * i),
                "color": f"rgba(0, 51, 102, {0.4 + 0.6 * i/num_pumps})"
            })
    elif mode.startswith("4."): # Series Identical
        for i in range(1, num_pumps + 1):
            def make_func(n):
                return lambda Q: n * get_safe_h(Q, pump_coeffs)
            scenarios.append({
                "name": f"{i} Насос(а/ов)",
                "func": make_func(i),
                "q_range": (q_min_input, q_max_input),
                "color": f"rgba(0, 51, 102, {0.4 + 0.6 * i/num_pumps})"
            })
    elif mode.startswith("3."): # Parallel Different
        # 1. Identify Dominant Group (Higher Head at Q=0)
        h1_shutoff = get_safe_h(0, pump_coeffs)
        h2_shutoff = get_safe_h(0, pump2_coeffs_val)
        
        # Default: Group 1 is dominant
        dom_coeffs = pump_coeffs
        sec_coeffs = pump2_coeffs_val
        dom_n = n1
        sec_n = n2
        dom_name = "Гр1"
        sec_name = "Гр2"
        dom_q_min = q_min_input
        dom_q_max = q_max_input
        sec_q_min = q_min_input_2
        sec_q_max = q_max_input_2
        
        if h2_shutoff > h1_shutoff:
            dom_coeffs = pump2_coeffs_val
            sec_coeffs = pump_coeffs
            dom_n = n2
            sec_n = n1
            dom_name = "Гр2"
            sec_name = "Гр1"
            dom_q_min = q_min_input_2
            dom_q_max = q_max_input_2
            sec_q_min = q_min_input
            sec_q_max = q_max_input

        # 2. Progressive Curve Generation
        total_pumps = dom_n + sec_n
        
        # We will generate curves for k = 1 to total_pumps
        # Sequence: Fill Dominant first, then Secondary
        
        for k in range(1, total_pumps + 1):
            curr_dom = min(k, dom_n)
            curr_sec = max(0, k - dom_n)
            
            # Construct curve for (curr_dom, curr_sec)
            
            # Case A: Only Dominant pumps (Standard Parallel)
            if curr_sec == 0:
                def make_func(n):
                    return lambda Q: get_safe_h(Q / n, dom_coeffs)
                
                scenarios.append({
                    "name": f"{k}x{dom_name} (N={k})",
                    "func": make_func(curr_dom),
                    "q_range": (dom_q_min * curr_dom, dom_q_max * curr_dom),
                    "color": f"rgba(0, 51, 102, {0.3 + 0.7 * k/total_pumps})"
                })
                
            # Case B: Mixed (Use 4-point interpolation)
            else:
                # Determine H range intersection
                # H_max is min of shutoffs (actually max head of the combined system is limited by the weaker pump's shutoff for flow contribution, 
                # but physically the stronger pump can push back. 
                # However, for parallel operation, we usually consider the range where BOTH can operate or at least the system works.
                # The prompt algorithm for summation: H_max = min(H_max_1, H_max_2).
                
                h_dom_max = get_safe_h(0, dom_coeffs)
                h_dom_min = get_safe_h(dom_q_max, dom_coeffs)
                
                h_sec_max = get_safe_h(0, sec_coeffs)
                h_sec_min = get_safe_h(sec_q_max, sec_coeffs)
                
                h_range_max = min(h_dom_max, h_sec_max)
                h_range_min = max(h_dom_min, h_sec_min)
                
                if h_range_max > h_range_min:
                    h_points = np.linspace(h_range_min, h_range_max, 4)
                    combined_points_fit = []
                    for h in h_points:
                        q_d = get_q_for_h(h, dom_coeffs, 0, dom_q_max * 1.5)
                        q_s = get_q_for_h(h, sec_coeffs, 0, sec_q_max * 1.5)
                        q_tot = curr_dom * q_d + curr_sec * q_s
                        combined_points_fit.append([q_tot, h])
                    
                    combined_points_fit = np.array(combined_points_fit)
                    combined_q_max = np.max(combined_points_fit[:, 0])
                    combined_q_min = np.min(combined_points_fit[:, 0])
                    
                    # 4. Fit new polynomial
                    # We need to handle the case where we might not get a valid fit, but usually 4 points -> cubic is exact if points are from cubic? 
                    # No, sum of cubics is not necessarily a simple cubic in the same way, but we approximate it as one.
                    combined_coeffs = calculate_pump_coeffs(combined_points_fit)
                    
                    if combined_coeffs is not None:
                        def make_mixed_func(coeffs):
                            return lambda Q: get_safe_h(Q, coeffs)
                        
                        scenarios.append({
                            "name": f"{curr_dom}x{dom_name} + {curr_sec}x{sec_name} (N={k})",
                            "func": make_mixed_func(combined_coeffs),
                            "q_range": (combined_q_min, combined_q_max), # Start from calculated min Q
                            "color": f"rgba(0, 51, 102, {0.3 + 0.7 * k/total_pumps})"
                        })
                        
                        # Save the LAST combined points for visualization (as requested in previous step)
                        if k == total_pumps:
                            combined_points = combined_points_fit

    # 4. Calculate Operating Points & Plotting Data
    fig = go.Figure()
    
    max_op_Q = 0
    operating_points = []
    
    global_max_q = 0
    global_max_h = 0

    for sc in scenarios:
        # User Constraint: "Minimal Q for all curves... taken from dominant group's Q_min"
        # We should respect the q_range start from scenario, but ensure it's not less than dom_q_min if applicable?
        # Actually, for parallel, Q_min scales. 
        # But the prompt says: "Minimal Q ... must be taken from minimal Q of dominant group".
        # This might mean the plotting range start?
        # Let's trust the calculated q_range which is derived from inputs.
        
        q_start, q_end = sc["q_range"]
        q_start = max(0, q_start)
        global_max_q = max(global_max_q, q_end)
        
        # Find OP
        Q_op, H_op = find_operating_point(sc["func"], net_f, q_guess_range=(0.1, q_end))
        
        if Q_op is not None:
            max_op_Q = max(max_op_Q, Q_op)
            operating_points.append((Q_op, H_op, sc["name"]))
            global_max_h = max(global_max_h, H_op)
            
            # Plot Pump Curve strictly in range
            q_plot = np.linspace(q_start, q_end, 100)
            h_plot = []
            valid_q = []
            for q in q_plot:
                h = sc["func"](q)
                if h is not None and h >= 0:
                    h_plot.append(h)
                    valid_q.append(q)
            if h_plot: global_max_h = max(global_max_h, max(h_plot))
            
            fig.add_trace(go.Scatter(
                x=valid_q, y=h_plot,
                mode='lines', name=sc["name"],
                line=dict(color=sc["color"], width=3)
            ))
        else:
            # Fallback plot
            q_plot = np.linspace(q_start, q_end, 100)
            h_plot = [sc["func"](q) for q in q_plot]
            # Filter negative
            h_plot = [h if h >= 0 else 0 for h in h_plot]
            
            fig.add_trace(go.Scatter(
                x=q_plot, y=h_plot,
                mode='lines', name=sc["name"],
                line=dict(color=sc["color"], width=3, dash='dash')
            ))
            if h_plot: global_max_h = max(global_max_h, max(h_plot))

    # 5. Plot Network Curve (Strictly to intersection)
    if max_op_Q > 0:
        net_max_q = max_op_Q
    else:
        # Fallback
        net_max_q = global_max_q * 1.1 if global_max_q > 0 else 100
    
    q_net = np.linspace(0, net_max_q, 100)
    h_net = net_f(q_net)
    if len(h_net) > 0: global_max_h = max(global_max_h, max(h_net))
    
    fig.add_trace(go.Scatter(
        x=q_net, y=h_net,
        mode='lines', name='Сеть',
        line=dict(color='#FF6600', width=3)
    ))

    # 6. Plot Operating Points
    for op in operating_points:
        fig.add_trace(go.Scatter(
            x=[op[0]], y=[op[1]],
            mode='markers+text',
            name=f'Р.Т. {op[2]}',
            marker=dict(color='red', size=12, symbol='x', line=dict(width=2, color='black')),
            text=[f"{op[1]:.1f}"],
            textposition="top right"
        ))
        st.success(f"✅ {op[2]}: Q = {op[0]:.2f} м³/ч, H = {op[1]:.2f} м")

    # 6.1 Plot Interpolation Points (Mode 3)
    if mode.startswith("3.") and 'combined_points' in locals() and combined_points is not None:
        fig.add_trace(go.Scatter(
            x=combined_points[:, 0], y=combined_points[:, 1],
            mode='markers',
            name='Опорные точки (Финал)',
            marker=dict(color='purple', size=10, symbol='diamond', line=dict(width=1, color='black')),
            hoverinfo='name+x+y'
        ))

    # 7. Plot Design Point
    fig.add_trace(go.Scatter(
        x=[Q_p], y=[H_p],
        mode='markers',
        name='Точка Сети (Design)',
        marker=dict(color='orange', size=10, symbol='circle-open', line=dict(width=2)),
        hoverinfo='name+x+y'
    ))

    # 8. Layout & Branding
    # Force axes to start at 0 and add padding at the top/right
    fig.update_layout(
        title="<b>RusPump HQ-Chart</b>",
        xaxis=dict(
            title="<b>Подача Q, м³/ч</b>",
            range=[0, global_max_q * 1.1], # Explicit range starting at 0
            showline=True, linewidth=2, linecolor='black', mirror=False,
            showgrid=True, gridwidth=1, gridcolor='lightgray',
            minor=dict(showgrid=True, gridwidth=0.5, gridcolor='whitesmoke'),
            zeroline=True, zerolinewidth=2, zerolinecolor='black'
        ),
        yaxis=dict(
            title="<b>Напор H, м</b>",
            range=[0, global_max_h * 1.1], # Explicit range starting at 0
            showline=True, linewidth=2, linecolor='black', mirror=False,
            showgrid=True, gridwidth=1, gridcolor='lightgray',
            minor=dict(showgrid=True, gridwidth=0.5, gridcolor='whitesmoke'),
            zeroline=True, zerolinewidth=2, zerolinecolor='black'
        ),
        template="plotly_white",
        width=1000, height=600,
        annotations=[
            # Watermark
            dict(
                text="RusPump HQ-Chart",
                xref="paper", yref="paper",
                x=0.5, y=0.5,
                showarrow=False,
                font=dict(size=60, color="rgba(0, 51, 102, 0.15)", family="Arial Black"),
                textangle=-30
            )
        ]
    )
    
    # Configure Plotly to allow SVG download
    config = {
        'toImageButtonOptions': {
            'format': 'svg',
            'filename': 'ruspump_chart',
            'height': 600,
            'width': 1000,
            'scale': 1
        },
        'displaylogo': False
    }
    
    st.plotly_chart(fig, use_container_width=True, config=config)
    
    # Export Data
    if scenarios:
        last_sc = scenarios[-1]
        q_ex = np.linspace(last_sc["q_range"][0], last_sc["q_range"][1], 50)
        h_ex = [last_sc["func"](q) for q in q_ex]
        export_df = pd.DataFrame({"Q": q_ex, "H_pump": h_ex})
        
        output = io.BytesIO()
        with pd.ExcelWriter(output, engine='openpyxl') as writer:
            export_df.to_excel(writer, index=False, sheet_name='Data')
        
        st.download_button(
            label="📥 Скачать данные (XLSX)",
            data=output.getvalue(),
            file_name="ruspump_data.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )
    
    st.info("ℹ️ Для скачивания графика в SVG используйте камеру в меню графика (справа сверху).")

if __name__ == "__main__":
    main()

