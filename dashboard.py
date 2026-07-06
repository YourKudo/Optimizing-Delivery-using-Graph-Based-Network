"""
Delhivery Network Intelligence Dashboard

A live Streamlit dashboard showing:
  - Network overview with real-time delay risk scores per facility
  - Top bottleneck hubs and corridors
  - Interactive ETA prediction (baseline vs graph model vs OSRM)
  - FTL vs Carting recommendation interface
  - Per-state and per-route-type breakdowns

USAGE
=====
Local:
  pip install streamlit plotly pandas networkx
  streamlit run dashboard.py

In Colab (uses ngrok to expose the local Streamlit server):
  !pip install streamlit plotly pyngrok
  !ngrok config add-authtoken YOUR_NGROK_TOKEN
  Then run the Colab launcher cells at the bottom of this file.

FILES REQUIRED (place in the same folder as this script):
  - node_audit.csv             (from Phase 2)
  - corridor_audit.csv         (from Phase 2)
  - top_bottlenecks.csv        (from Phase 2)
  - route_recommendations.csv  (from Phase 4)
  - graph_simple.gpickle       (from Phase 1)
  - results_strategy_A_direct.csv  (from Phase 3)
"""

import streamlit as st
import pandas as pd
import numpy as np
import networkx as nx
import pickle
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

# ===========================================================================
# Page config
# ===========================================================================
st.set_page_config(
    page_title='Delhivery Network Intelligence',
    page_icon='🚚',
    layout='wide',
    initial_sidebar_state='expanded',
)

# ===========================================================================
# Data loading (cached so it's fast)
# ===========================================================================
DATA_DIR = Path('.')  # change this if files are elsewhere

@st.cache_data
def load_data():
    """Load every CSV / pickle. Cached — only reads once per session."""
    node_audit = pd.read_csv(DATA_DIR / 'node_audit.csv')
    corridor_audit = pd.read_csv(DATA_DIR / 'corridor_audit.csv')
    top5 = pd.read_csv(DATA_DIR / 'top_bottlenecks.csv')

    # Optional Phase 3 / 4 files
    results = None
    if (DATA_DIR / 'results_strategy_A_direct.csv').exists():
        results = pd.read_csv(DATA_DIR / 'results_strategy_A_direct.csv')

    recs = None
    if (DATA_DIR / 'route_recommendations.csv').exists():
        recs = pd.read_csv(DATA_DIR / 'route_recommendations.csv')

    return node_audit, corridor_audit, top5, results, recs

@st.cache_resource
def load_graph():
    with open(DATA_DIR / 'graph_simple.gpickle', 'rb') as f:
        return pickle.load(f)

# ===========================================================================
# Sidebar — navigation + filters
# ===========================================================================
st.sidebar.title('🚚 Delhivery Network')
st.sidebar.markdown('---')
page = st.sidebar.radio('Navigate', [
    '📊 Overview',
    '🔥 Bottleneck Hubs',
    '🛣️ Corridors',
    '⚡ Real-time Risk Scoring',
    '🎯 Model Performance',
    '📋 Route Decisions',
])

st.sidebar.markdown('---')
st.sidebar.caption('Data window: Sep–Oct 2018')
st.sidebar.caption('Network: 1,590 nodes · 2,508 corridors')

# ===========================================================================
# Load
# ===========================================================================
try:
    node_audit, corridor_audit, top5, results, recs = load_data()
    G = load_graph()
except FileNotFoundError as e:
    st.error(f'Required data file not found: {e.filename}')
    st.info('Make sure node_audit.csv, corridor_audit.csv, top_bottlenecks.csv, and graph_simple.gpickle '
            'are in the same folder as this dashboard script.')
    st.stop()

# Pre-compute a few network stats once
network_total_breach_hrs = node_audit['total_breach_hours'].sum() / 2  # divided by 2 since in+out double-counts

# ===========================================================================
# PAGE 1 — OVERVIEW
# ===========================================================================
if page == '📊 Overview':
    st.title('Delhivery Logistics Network — Live Intelligence')
    st.caption('Bottleneck-aware view of the hub-and-spoke delivery network')

    # Top-line KPIs
    col1, col2, col3, col4 = st.columns(4)
    col1.metric('Facilities', f'{G.number_of_nodes():,}')
    col2.metric('Corridors',  f'{G.number_of_edges():,}')
    col3.metric('SLA Breach (hours)', f'{network_total_breach_hrs:,.0f}')
    col4.metric('Chronic Corridors', f'{(corridor_audit["is_chronic"]).sum():,}',
                f'{corridor_audit["is_chronic"].mean()*100:.0f}% of network')

    st.markdown('---')

    # Two-column layout
    left, right = st.columns([5, 4])

    with left:
        st.subheader('Top 10 Hubs by SLA Breach Contribution')
        plot_df = node_audit.head(10).copy()
        plot_df['short_name'] = plot_df['name'].str.split('_').str[0].str[:20]
        fig = px.bar(
            plot_df, x='breach_contribution_pct', y='short_name',
            orientation='h',
            color='betweenness',
            color_continuous_scale='Reds',
            labels={'breach_contribution_pct': 'Breach contribution (%)',
                    'short_name': '',
                    'betweenness': 'Betweenness'},
            hover_data=['total_trips', 'in_degree', 'out_degree'],
        )
        fig.update_layout(height=420, yaxis={'categoryorder':'total ascending'},
                          margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(fig, use_container_width=True)

    with right:
        st.subheader('Corridor Severity Distribution')
        sev_counts = corridor_audit['severity'].value_counts().reindex(
            ['ok','mild','moderate','severe','critical']).fillna(0)
        sev_colors = {'ok':'#2ca02c','mild':'#ffcc00','moderate':'#ff8c00',
                      'severe':'#dc3545','critical':'#8b0000'}
        fig = go.Figure(go.Bar(
            x=sev_counts.index,
            y=sev_counts.values,
            marker_color=[sev_colors[s] for s in sev_counts.index],
            text=[f'{v:,.0f}<br>({v/sev_counts.sum()*100:.1f}%)' for v in sev_counts.values],
            textposition='outside',
        ))
        fig.update_layout(height=420,
                          xaxis_title='Severity (delay factor)',
                          yaxis_title='Corridors',
                          margin=dict(l=10, r=10, t=20, b=10),
                          showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    st.markdown('---')

    # Pareto chart
    st.subheader('Pareto: SLA Breach is Concentrated in a Small Fraction of Corridors')
    breach_sorted = np.sort(corridor_audit['total_breach_hrs'].values)[::-1]
    cum_pct = np.cumsum(breach_sorted) / breach_sorted.sum() * 100
    rank = np.arange(1, len(breach_sorted)+1)

    fig = make_pareto = go.Figure()
    fig.add_trace(go.Bar(x=rank[:200], y=breach_sorted[:200], name='Hours of breach',
                          marker_color='steelblue', opacity=0.7))
    fig.add_trace(go.Scatter(x=rank, y=cum_pct, name='Cumulative %', mode='lines',
                              line=dict(color='crimson', width=3), yaxis='y2'))

    # Annotation lines at 50/80/95%
    for pct in [50, 80, 95]:
        idx = int(np.argmax(cum_pct >= pct)) + 1
        fig.add_hline(y=pct, line_dash='dash', line_color='gray',
                      annotation_text=f'{pct}% at rank #{idx}', yref='y2')

    fig.update_layout(
        xaxis_title='Corridor rank (sorted by breach)',
        yaxis=dict(title='Hours of breach'),
        yaxis2=dict(title='Cumulative %', overlaying='y', side='right', range=[0,105]),
        height=400, margin=dict(l=10, r=10, t=20, b=10),
    )
    st.plotly_chart(fig, use_container_width=True)

# ===========================================================================
# PAGE 2 — BOTTLENECK HUBS
# ===========================================================================
elif page == '🔥 Bottleneck Hubs':
    st.title('Bottleneck Hubs — Where the Damage Concentrates')

    n_show = st.slider('Number of hubs to display', 5, 50, 15)

    # Search filter
    search = st.text_input('🔍 Filter by name or state (optional)', '')
    if search:
        filtered = node_audit[
            node_audit['name'].str.contains(search, case=False, na=False)
        ].head(n_show)
    else:
        filtered = node_audit.head(n_show)

    # Display the table
    display_df = filtered[['rank', 'name', 'total_breach_hours', 'breach_contribution_pct',
                            'betweenness', 'clustering', 'in_degree', 'out_degree', 'total_trips']].copy()
    display_df.columns = ['Rank', 'Facility', 'Breach (hrs)', 'Breach %',
                          'Betweenness', 'Clustering', 'In-deg', 'Out-deg', 'Trips']

    st.dataframe(display_df.style.format({
        'Breach (hrs)': '{:.0f}',
        'Breach %': '{:.2f}%',
        'Betweenness': '{:.4f}',
        'Clustering': '{:.3f}',
    }), use_container_width=True, hide_index=True)

    st.markdown('---')

    # Scatter: betweenness vs breach
    st.subheader('Structural Importance vs Damage Contribution')
    st.caption('Top-right = high structural AND high damage = primary intervention targets')

    plot_df = node_audit[node_audit['breach_contribution_pct'] > 0.01].copy()
    plot_df['short_name'] = plot_df['name'].str.split('_').str[0].str[:15]

    fig = px.scatter(
        plot_df, x='betweenness', y='breach_contribution_pct',
        size='total_trips', color='clustering',
        color_continuous_scale='RdYlGn_r',
        hover_data=['name', 'in_degree', 'out_degree'],
        log_y=True,
        labels={'breach_contribution_pct':'Breach contribution (%)',
                'betweenness':'Betweenness centrality',
                'clustering':'Clustering (low = bridge node)'},
    )
    # Annotate top 5 manually
    for _, row in node_audit.head(5).iterrows():
        fig.add_annotation(x=row['betweenness'], y=row['breach_contribution_pct'],
                            text=str(row['name']).split('_')[0][:14],
                            showarrow=False, yshift=12, font=dict(size=11, color='black'))
    fig.update_layout(height=550, margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(fig, use_container_width=True)

# ===========================================================================
# PAGE 3 — CORRIDORS
# ===========================================================================
elif page == '🛣️ Corridors':
    st.title('Bottleneck Corridors')

    col1, col2 = st.columns(2)
    sev_filter = col1.multiselect('Severity', ['ok','mild','moderate','severe','critical'],
                                   default=['severe','critical'])
    min_trips = col2.number_input('Minimum trips', min_value=1, value=10)

    filtered = corridor_audit[
        (corridor_audit['severity'].isin(sev_filter)) &
        (corridor_audit['n_trips'] >= min_trips)
    ].copy()

    st.write(f'**{len(filtered):,} corridors match these filters**')

    display_df = filtered.head(50)[['source_name','destination_name','median_factor',
                                     'median_delay_min','total_breach_hrs','n_trips','severity']].copy()
    display_df.columns = ['Source', 'Destination', 'Factor', 'Delay (min)',
                           'Breach (hrs)', 'Trips', 'Severity']
    st.dataframe(display_df.style.format({
        'Factor': '{:.2f}',
        'Delay (min)': '{:.0f}',
        'Breach (hrs)': '{:.0f}',
    }), use_container_width=True, hide_index=True)

    st.markdown('---')

    st.subheader('Top 15 Worst Corridors by Total Breach')
    top_corr = filtered.head(15).copy()
    top_corr['lane'] = (top_corr['source_name'].str.split('_').str[0] + ' → ' +
                        top_corr['destination_name'].str.split('_').str[0])
    fig = px.bar(top_corr.iloc[::-1], x='total_breach_hrs', y='lane', orientation='h',
                  color='median_factor', color_continuous_scale='RdYlGn_r',
                  labels={'total_breach_hrs':'Total breach (hours)', 'lane':'',
                          'median_factor':'Delay factor'},
                  hover_data=['n_trips'])
    fig.update_layout(height=550, margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(fig, use_container_width=True)

# ===========================================================================
# PAGE 4 — REAL-TIME RISK SCORING (the live demo piece)
# ===========================================================================
elif page == '⚡ Real-time Risk Scoring':
    st.title('Real-time Delay Risk Scoring')
    st.caption('Select a source facility to see live risk metrics for all its outbound corridors')

    # Source selector
    sources = sorted(node_audit['name'].dropna().unique().tolist())
    src_choice = st.selectbox('Source facility', sources, index=0)

    src_row = node_audit[node_audit['name']==src_choice].iloc[0]
    src_code = src_row['facility']

    # Risk dashboard for this hub
    c1, c2, c3, c4 = st.columns(4)
    c1.metric('Breach contribution', f'{src_row["breach_contribution_pct"]:.2f}%')
    c2.metric('Betweenness', f'{src_row["betweenness"]:.4f}')
    c3.metric('Clustering', f'{src_row["clustering"]:.3f}',
              help='Low (<0.1) = bridge node, no alternate paths')
    c4.metric('Total trips', f'{src_row["total_trips"]:,}')

    # Compose a risk score (combination)
    breach_norm = src_row['breach_contribution_pct'] / node_audit['breach_contribution_pct'].max()
    bw_norm     = src_row['betweenness'] / node_audit['betweenness'].max()
    cl_inv      = 1 - src_row['clustering']
    risk_score  = (0.5*breach_norm + 0.3*bw_norm + 0.2*cl_inv) * 100

    # Risk gauge
    fig = go.Figure(go.Indicator(
        mode='gauge+number',
        value=risk_score,
        title={'text': 'Composite Risk Score (0-100)'},
        gauge={
            'axis': {'range':[0, 100]},
            'bar': {'color':'#dc3545' if risk_score>60 else '#ff8c00' if risk_score>30 else '#2ca02c'},
            'steps': [
                {'range':[0,30], 'color':'#d4edda'},
                {'range':[30,60], 'color':'#fff3cd'},
                {'range':[60,100], 'color':'#f8d7da'},
            ],
        },
    ))
    fig.update_layout(height=300, margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig, use_container_width=True)

    st.markdown('---')

    # Outgoing corridors from this hub
    st.subheader(f'Outbound corridors from {src_choice}')

    if src_code in G.nodes():
        out_edges = []
        for u, v, d in G.out_edges(src_code, data=True):
            out_edges.append({
                'Destination': G.nodes[v].get('name', v),
                'Delay Factor (median observed)': d.get('median_factor', np.nan),
                'Edge Weight (shrunk)': d.get('weight', np.nan),
                'Breach (hrs)': d.get('breach', 0) / 60,
                'Trips': d.get('n_trips', 0),
                'Distance (km)': d.get('distance', np.nan),
            })
        if out_edges:
            out_df = pd.DataFrame(out_edges).sort_values('Breach (hrs)', ascending=False)
            st.dataframe(out_df.style.format({
                'Delay Factor (median observed)': '{:.2f}',
                'Edge Weight (shrunk)': '{:.2f}',
                'Breach (hrs)': '{:.0f}',
                'Distance (km)': '{:.0f}',
            }), use_container_width=True, hide_index=True)
        else:
            st.info('No outbound corridors found for this facility.')
    else:
        st.warning('This facility is not in the training graph (cold-start node).')

# ===========================================================================
# PAGE 5 — MODEL PERFORMANCE
# ===========================================================================
elif page == '🎯 Model Performance':
    st.title('ETA Prediction Model — Performance Comparison')

    if results is None:
        st.warning('results_strategy_A_direct.csv not found. Run Phase 3 to populate.')
    else:
        st.subheader('Headline Comparison: OSRM vs Baseline vs Graph Model')
        st.dataframe(results.style.format({
            'MAE_minutes': '{:.1f}',
            'within_15pct': '{:.1f}%',
            'RMSE': '{:.1f}',
        }), use_container_width=True, hide_index=True)

        st.markdown('---')

        col1, col2 = st.columns(2)
        with col1:
            fig = px.bar(results, x='label', y='MAE_minutes', color='label',
                          title='MAE (lower is better)',
                          labels={'MAE_minutes':'MAE (minutes)','label':''})
            fig.update_layout(showlegend=False, height=400, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            fig = px.bar(results, x='label', y='within_15pct', color='label',
                          title='Within 15% accuracy (higher is better)',
                          labels={'within_15pct':'% of trips','label':''})
            fig.update_layout(showlegend=False, height=400, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig, use_container_width=True)

        st.markdown('---')

        # Compute lifts
        osrm_mae = results.iloc[0]['MAE_minutes']
        graph_mae = results.iloc[-1]['MAE_minutes']
        graph_w15 = results.iloc[-1]['within_15pct']
        osrm_w15 = results.iloc[0]['within_15pct']

        st.subheader('The Graph Advantage')
        c1, c2, c3 = st.columns(3)
        c1.metric('MAE reduction vs OSRM',
                  f'{osrm_mae-graph_mae:.0f} min',
                  f'{(osrm_mae-graph_mae)/osrm_mae*100:.0f}% better')
        c2.metric('Within-15% lift vs OSRM',
                  f'+{graph_w15-osrm_w15:.1f} pp',
                  f'{graph_w15/osrm_w15:.0f}× improvement')
        c3.metric('Graph model MAE', f'{graph_mae:.0f} min')

# ===========================================================================
# PAGE 6 — ROUTE DECISIONS
# ===========================================================================
elif page == '📋 Route Decisions':
    st.title('FTL vs Carting — Recommendation Review')

    if recs is None:
        st.warning('route_recommendations.csv not found. Run Phase 4 to populate.')
    else:
        # KPIs
        c1, c2, c3 = st.columns(3)
        c1.metric('Total recommendations', f'{len(recs):,}')
        agree_pct = recs['agrees_with_actual'].mean()*100
        c2.metric('Framework agrees with operator', f'{agree_pct:.1f}%')
        n_switch = (~recs['agrees_with_actual']).sum()
        c3.metric('Suggested switches', f'{n_switch:,}',
                  f'{n_switch/len(recs)*100:.1f}% of shipments')

        st.markdown('---')

        # Distribution: actual vs recommended
        col1, col2 = st.columns(2)
        with col1:
            actual_dist = recs['actual_used'].value_counts()
            fig = px.pie(values=actual_dist.values, names=actual_dist.index,
                          title='Actual route_type used',
                          color_discrete_map={'FTL':'#dc3545','Carting':'#2ca02c'})
            fig.update_layout(height=350, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            rec_dist = recs['recommended'].value_counts()
            fig = px.pie(values=rec_dist.values, names=rec_dist.index,
                          title='Framework recommendation',
                          color_discrete_map={'FTL':'#dc3545','Carting':'#2ca02c'})
            fig.update_layout(height=350, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig, use_container_width=True)

        st.markdown('---')

        st.subheader('Where Operator and Framework Disagree')
        disagree = recs[~recs['agrees_with_actual']].copy()

        if len(disagree) > 0:
            st.caption(f'{len(disagree):,} shipments where the framework would have made a different choice. '
                       f'Showing first 100.')
            disp = disagree.head(100).copy()
            cols_to_show = [c for c in ['source_first_name','dest_last_name',
                                         'total_osrm_dist','total_osrm_time',
                                         'actual_used','recommended']
                            if c in disp.columns]
            st.dataframe(disp[cols_to_show], use_container_width=True, hide_index=True)

# ===========================================================================
# Footer
# ===========================================================================
st.markdown('---')
st.caption('Built from the Delhivery graph-based ETA project — Phases 1-4. '
            'For methodology, see the strategy memo.')
