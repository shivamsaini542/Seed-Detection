import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import matplotlib.pyplot as plt
import seaborn as sns

# Configure the page
st.set_page_config(
    page_title="Farm Weed Seed Detection Dashboard",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS with enhanced styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.8rem;
        color: #2e7d32;
        text-align: center;
        margin-bottom: 2rem;
        font-weight: bold;
        padding: 1rem;
        background: linear-gradient(135deg, #e8f5e9 0%, #c8e6c9 100%);
        border-radius: 15px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .section-header {
        font-size: 1.8rem;
        color: #1b5e20;
        margin: 1.5rem 0 1rem 0;
        font-weight: bold;
        padding: 0.5rem 1rem;
        background-color: #f1f8e9;
        border-radius: 10px;
        border-left: 5px solid #4caf50;
    }
    .subsection-header {
        font-size: 1.3rem;
        color: #388e3c;
        margin: 1rem 0 0.5rem 0;
        font-weight: 600;
    }
    .farm-info {
        background: linear-gradient(135deg, #e8f5e9 0%, #c8e6c9 100%);
        padding: 1.5rem;
        border-radius: 15px;
        border: 2px solid #4caf50;
        margin-bottom: 1.5rem;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .metric-card {
        background: linear-gradient(135deg, #f1f8e9 0%, #dcedc8 100%);
        padding: 1.2rem;
        border-radius: 12px;
        text-align: center;
        border: 2px solid #aed581;
        margin: 0.7rem 0;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
        transition: transform 0.2s ease;
    }
    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 8px rgba(0,0,0,0.1);
    }
    .metric-value {
        font-size: 1.8rem;
        font-weight: bold;
        color: #2e7d32;
        margin: 0.5rem 0;
    }
    .metric-label {
        font-size: 0.9rem;
        color: #558b2f;
        font-weight: 500;
    }
    .risk-high { background: linear-gradient(135deg, #ffebee 0%, #ffcdd2 100%); border-color: #f44336; }
    .risk-medium { background: linear-gradient(135deg, #fff3e0 0%, #ffe0b2 100%); border-color: #ff9800; }
    .risk-low { background: linear-gradient(135deg, #e8f5e9 0%, #c8e6c9 100%); border-color: #4caf50; }
    .sidebar .sidebar-content {
        background: linear-gradient(180deg, #e8f5e9 0%, #f1f8e9 100%);
    }
    .stButton>button {
        background: linear-gradient(135deg, #4caf50 0%, #2e7d32 100%);
        color: white;
        border: none;
        padding: 0.5rem 1rem;
        border-radius: 8px;
        font-weight: bold;
    }
    .stDownloadButton>button {
        background: linear-gradient(135deg, #2196f3 0%, #1976d2 100%);
        color: white;
        border: none;
        padding: 0.5rem 1rem;
        border-radius: 8px;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# Title
st.markdown('<h1 class="main-header"> Farm Weed Seed Detection & Analysis Dashboard</h1>', unsafe_allow_html=True)

# Weed seed types with enhanced information
WEED_SEEDS = [
    "Ageratum conyzoidis",
    "Amaranthus spinosus", 
    "Echinochloa colona",
    "Echinochloa crus-galli",
    "Parthenium hysterophorus"
]

WEED_SEED_INFO = {
    "Ageratum conyzoidis": {
        "risk_level": "Medium",
        "impact": "Reduces crop yield by 20-40%",
        "control": "Herbicide application recommended",
        "color": "#d34545"
    },
    "Amaranthus spinosus": {
        "risk_level": "High", 
        "impact": "Competes aggressively for nutrients",
        "control": "Manual removal + herbicide",
        "color": "#62be62"
    },
    "Echinochloa colona": {
        "risk_level": "Medium",
        "impact": "Affects water utilization",
        "control": "Pre-emergence herbicides",
        "color": "#3B3BD4"
    },
    "Echinochloa crus-galli": {
        "risk_level": "High",
        "impact": "Rapid spread, hard to control",
        "control": "Combined approach needed",
        "color": "#ECEC56"
    },
    "Parthenium hysterophorus": {
        "risk_level": "Very High",
        "impact": "Toxic to crops and animals",
        "control": "Urgent intervention required",
        "color": "#CC53CC"
    }
}

# Fixed village and farm data with enhanced information
VILLAGE_DATA = {
    "name": "Rajgurunagar",
    "district": "Pune",
    "state": "Maharashtra",
    "farm_name": "Green Valley Farm",
    "latitude": 18.8500,
    "longitude": 73.9500,
    "crop_type": "Sugarcane",
    "farm_size": 10,
    "soil_type": "Black Cotton Soil",
    "last_survey": "2024-01-15",
    "next_survey": "2024-02-15",
    "manager": "Rajesh Kumar",
    "contact": "+91-9876543210"
}

def generate_detection_data():
    """Generate comprehensive weed seed detection data for the farm"""
    np.random.seed(42)
    
    # Generate detection points across the farm area
    num_points = 200  # Increased points for better visualization
    detection_data = []
    
    for i in range(num_points):
        # Generate points within farm boundaries (approx 500m radius)
        lat_offset = np.random.uniform(-0.004, 0.004)
        lon_offset = np.random.uniform(-0.004, 0.004)
        
        lat = VILLAGE_DATA["latitude"] + lat_offset
        lon = VILLAGE_DATA["longitude"] + lon_offset
        
        # Generate detection levels for each weed seed
        seed_detections = {}
        
        # Different distribution patterns for each seed type
        for seed in WEED_SEEDS:
            if seed == "Ageratum conyzoidis":
                # Higher in northern areas
                intensity = max(0, min(100, np.random.normal(60, 20) + (20 if lat_offset > 0 else 0)))
            elif seed == "Amaranthus spinosus":
                # Random distribution
                intensity = max(0, min(100, np.random.normal(45, 25)))
            elif seed == "Echinochloa colona":
                # Higher in lower elevations (southern areas)
                intensity = max(0, min(100, np.random.normal(55, 15) + (15 if lat_offset < 0 else 0)))
            elif seed == "Echinochloa crus-galli":
                # Cluster in center
                distance_from_center = np.sqrt(lat_offset**2 + lon_offset**2)
                intensity = max(0, min(100, 70 - distance_from_center * 5000))
            else:  # Parthenium hysterophorus
                # Higher near edges
                distance_from_center = np.sqrt(lat_offset**2 + lon_offset**2)
                intensity = max(0, min(100, 30 + distance_from_center * 6000))
            
            seed_detections[seed] = round(float(intensity), 1)  # Ensure float type
        
        # Add overall risk score
        avg_intensity = np.mean(list(seed_detections.values()))
        risk_level = "High" if avg_intensity > 60 else "Medium" if avg_intensity > 30 else "Low"
        
        detection_data.append({
            'point_id': i + 1,
            'latitude': round(lat, 6),
            'longitude': round(lon, 6),
            'risk_level': risk_level,
            'avg_intensity': round(float(avg_intensity), 1),  # Ensure float type
            **seed_detections
        })
    
    df = pd.DataFrame(detection_data)
    
    # Ensure all weed seed columns are numeric
    for seed in WEED_SEEDS:
        df[seed] = pd.to_numeric(df[seed], errors='coerce')
    
    return df

def create_seed_distribution_chart(detection_df):
    """Create an enhanced bar chart showing seed distribution percentages"""
    avg_detections = detection_df[WEED_SEEDS].mean().sort_values(ascending=False)
    
    fig = go.Figure()
    
    for i, (seed, value) in enumerate(avg_detections.items()):
        risk_color = WEED_SEED_INFO[seed]["color"]
        fig.add_trace(go.Bar(
            x=[seed],
            y=[value],
            name=seed,
            marker_color=risk_color,
            text=[f'{value:.1f}%'],
            textposition='auto',
            hovertemplate=f'<b>{seed}</b><br>Average: {value:.1f}%<br>Risk: {WEED_SEED_INFO[seed]["risk_level"]}<extra></extra>'
        ))
    
    fig.update_layout(
        title='Average Detection Level by Weed Seed Type',
        xaxis_title='Weed Seed Type',
        yaxis_title='Average Detection Percentage',
        showlegend=False,
        height=450,
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(size=12)
    )
    
    return fig

def get_top_seeds(row, n=2):
    """Get top n weed seeds by detection percentage for a given row"""
    seed_values = {}
    for seed in WEED_SEEDS:
        seed_values[seed] = row[seed]
    
    # Sort by value descending and get top n
    sorted_seeds = sorted(seed_values.items(), key=lambda x: x[1], reverse=True)[:n]
    return sorted_seeds

def create_detection_map(detection_df):
    """Create an enhanced scatter map showing detection points for all seeds"""
    fig = go.Figure()
    
    # Add farm boundary as a circle
    farm_lat, farm_lon = VILLAGE_DATA["latitude"], VILLAGE_DATA["longitude"]
    
    # Create a circle around the farm
    theta = np.linspace(0, 2*np.pi, 100)
    circle_radius = 0.004  # Approx 500m radius
    circle_lats = farm_lat + circle_radius * np.sin(theta)
    circle_lons = farm_lon + circle_radius * np.cos(theta)
    
    fig.add_trace(go.Scattermapbox(
        lat=circle_lats,
        lon=circle_lons,
        mode='lines',
        line=dict(width=2, color='green'),
        fill='toself',
        fillcolor='rgba(0, 255, 0, 0.1)',
        name='Farm Boundary',
        showlegend=True
    ))
    
    # Add detection points colored by risk level
    risk_colors = {'High': 'red', 'Medium': 'orange', 'Low': 'green'}
    
    for risk_level in ['High', 'Medium', 'Low']:
        risk_data = detection_df[detection_df['risk_level'] == risk_level]
        if len(risk_data) > 0:
            # Calculate average intensity for hover info
            hover_text = []
            for idx, row in risk_data.iterrows():
                top_seeds = get_top_seeds(row, 2)
                seed_info = "<br>".join([f"{seed}: {value}%" for seed, value in top_seeds])
                hover_text.append(f"<b>Risk: {risk_level}</b><br>{seed_info}")
            
            fig.add_trace(go.Scattermapbox(
                lat=risk_data['latitude'],
                lon=risk_data['longitude'],
                mode='markers',
                marker=dict(
                    size=10,
                    color=risk_colors[risk_level],
                    opacity=0.8,
                    symbol='circle'
                ),
                name=f'{risk_level} Risk',
                text=hover_text,
                hovertemplate='%{text}<extra></extra>'
            ))
    
    # Add farm center marker
    fig.add_trace(go.Scattermapbox(
        lat=[farm_lat],
        lon=[farm_lon],
        mode='markers',
        marker=dict(size=20, color='blue', symbol='star'),
        name='Farm Center',
        hovertemplate='<b>Farm Center</b><br>Green Valley Farm<extra></extra>'
    ))
    
    fig.update_layout(
        mapbox=dict(
            style='open-street-map',
            center=dict(lat=farm_lat, lon=farm_lon),
            zoom=14
        ),
        height=600,
        margin=dict(l=0, r=0, t=30, b=0),
        title='Weed Seed Detection Risk Map',
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    
    return fig

def create_heatmaps(detection_df):
    """Create heatmaps for all weed seeds"""
    # Create subplots
    cols = 3
    rows = (len(WEED_SEEDS) + cols - 1) // cols
    
    fig = make_subplots(
        rows=rows, 
        cols=cols,
        subplot_titles=WEED_SEEDS,
        vertical_spacing=0.15,
        horizontal_spacing=0.08
    )
    
    for i, seed in enumerate(WEED_SEEDS):
        row = (i // cols) + 1
        col = (i % cols) + 1
        
        # Create heatmap data
        heatmap_data = detection_df.pivot_table(
            values=seed,
            index=pd.cut(detection_df['latitude'], bins=8),
            columns=pd.cut(detection_df['longitude'], bins=8),
            aggfunc='mean'
        )
        
        # Convert to numeric for plotting
        x_labels = [f'{col.left:.6f}' for col in heatmap_data.columns]
        y_labels = [f'{idx.left:.6f}' for idx in heatmap_data.index]
        
        fig.add_trace(
            go.Heatmap(
                z=heatmap_data.values,
                x=x_labels,
                y=y_labels,
                colorscale=[[0, 'green'], [0.5, 'yellow'], [1, 'red']],
                colorbar=dict(title='Detection %', len=0.8/rows),
                name=seed,
                hovertemplate='Lat: %{y}<br>Lon: %{x}<br>Detection: %{z}%<br>Seed: ' + seed + '<extra></extra>',
                showscale=(i == 0)  # Only show colorbar for first subplot
            ),
            row=row, col=col
        )
    
    fig.update_layout(
        height=400 * rows,
        title_text="Weed Seed Detection Heatmaps - All Seed Types",
        showlegend=False,
        font=dict(size=10)
    )
    
    return fig

def create_correlation_heatmap(detection_df):
    """Create a correlation heatmap between different weed seeds"""
    # Ensure all columns are numeric for correlation
    numeric_df = detection_df[WEED_SEEDS].apply(pd.to_numeric, errors='coerce')
    corr_matrix = numeric_df.corr()
    
    fig = go.Figure(data=go.Heatmap(
        z=corr_matrix.values,
        x=WEED_SEEDS,
        y=WEED_SEEDS,
        colorscale='RdYlBu_r',
        zmin=-1,
        zmax=1,
        text=corr_matrix.round(2).values,
        texttemplate='%{text}',
        textfont={"size": 10},
        hovertemplate='<b>%{y} vs %{x}</b><br>Correlation: %{z:.2f}<extra></extra>'
    ))
    
    fig.update_layout(
        title='Correlation Between Different Weed Seed Types',
        height=500,
        xaxis_title='Weed Seed Types',
        yaxis_title='Weed Seed Types'
    )
    
    return fig

def create_risk_analysis(detection_df):
    """Create risk analysis visualization"""
    # Calculate risk distribution
    risk_counts = detection_df['risk_level'].value_counts()
    
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=['Risk Level Distribution', 'Average Detection by Risk Level'],
        specs=[[{"type": "pie"}, {"type": "bar"}]]
    )
    
    # Pie chart for risk distribution
    colors = {'High': 'red', 'Medium': 'orange', 'Low': 'green'}
    fig.add_trace(
        go.Pie(
            labels=risk_counts.index,
            values=risk_counts.values,
            marker=dict(colors=[colors[risk] for risk in risk_counts.index]),
            hole=0.4,
            name="Risk Distribution"
        ),
        row=1, col=1
    )
    
    # Bar chart for average detection by risk level
    avg_by_risk = detection_df.groupby('risk_level')[WEED_SEEDS].mean().mean(axis=1)
    fig.add_trace(
        go.Bar(
            x=avg_by_risk.index,
            y=avg_by_risk.values,
            marker_color=[colors[risk] for risk in avg_by_risk.index],
            text=avg_by_risk.round(1).values,
            textposition='auto',
            name="Avg Detection"
        ),
        row=1, col=2
    )
    
    fig.update_layout(height=400, showlegend=False)
    fig.update_yaxes(title_text="Average Detection %", row=1, col=2)
    
    return fig

# Generate data
detection_df = generate_detection_data()

# Enhanced Sidebar
with st.sidebar:
    st.markdown("###  Farm Overview")
    
    col1, col2 = st.columns([1, 3])
    with col1:
        st.markdown("🌱")
    with col2:
        st.markdown(f"**{VILLAGE_DATA['farm_name']}**")
    
    st.markdown(f"""
    ** Location:** {VILLAGE_DATA['name']}, {VILLAGE_DATA['district']}
    ** Last Survey:** {VILLAGE_DATA['last_survey']}
    ** Manager:** {VILLAGE_DATA['manager']}
    ** Contact:** {VILLAGE_DATA['contact']}
    """)
    
    st.markdown("---")
    st.markdown("###  Quick Stats")
    
    # Calculate overall statistics
    total_points = len(detection_df)
    high_risk_points = len(detection_df[detection_df['risk_level'] == 'High'])
    avg_detection = detection_df[WEED_SEEDS].mean().mean()
    
    st.metric("Total Sampling Points", total_points)
    st.metric("High Risk Areas", high_risk_points)
    st.metric("Avg Detection Rate", f"{avg_detection:.1f}%")
    
    st.markdown("---")
    st.markdown("###  Controls")
    
    # Date range selector
    date_range = st.date_input("Survey Date Range", 
                              [pd.to_datetime(VILLAGE_DATA['last_survey']), 
                               pd.to_datetime(VILLAGE_DATA['next_survey'])])
    
    # Risk threshold slider
    risk_threshold = st.slider("High Risk Threshold (%)", 50, 80, 60)
    
    # Download button
    csv = detection_df.to_csv(index=False)
    st.download_button(
        label=" Download Detection Data",
        data=csv,
        file_name="weed_seed_detection_data.csv",
        mime="text/csv",
    )

# Main content layout
# Farm Information Header
st.markdown(f"""
<div class="farm-info">
    <div style="display: flex; justify-content: space-between; align-items: center;">
        <div>
            <h3 style="margin: 0; color: #1b5e20;">{VILLAGE_DATA['farm_name']}</h3>
            <p style="margin: 0.5rem 0; font-size: 1.1rem;"><strong> {VILLAGE_DATA['name']}, {VILLAGE_DATA['district']} District, {VILLAGE_DATA['state']}</strong></p>
        </div>
        <div style="text-align: right;">
            <p style="margin: 0.2rem 0;"><strong> Crop:</strong> {VILLAGE_DATA['crop_type']}</p>
            <p style="margin: 0.2rem 0;"><strong> Size:</strong> {VILLAGE_DATA['farm_size']} acres</p>
            <p style="margin: 0.2rem 0;"><strong> Last Survey:</strong> {VILLAGE_DATA['last_survey']}</p>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# Key Metrics Row
st.markdown('<h3 class="section-header"> Key Detection Metrics</h3>', unsafe_allow_html=True)

# Calculate metrics for all seeds
metrics_data = {}
for seed in WEED_SEEDS:
    seed_data = detection_df[seed]
    high_detection = (seed_data > 70).sum()
    metrics_data[seed] = {
        'average': seed_data.mean(),
        'high_count': high_detection,
        'risk_level': WEED_SEED_INFO[seed]["risk_level"]
    }

# Create metrics columns
metric_cols = st.columns(5)
for idx, seed in enumerate(WEED_SEEDS):
    with metric_cols[idx]:
        risk_class = f"risk-{metrics_data[seed]['risk_level'].lower().replace(' ', '-')}"
        if "very" in risk_class:
            risk_class = "risk-high"
        
        st.markdown(f"""
        <div class="metric-card {risk_class}">
            <div class="metric-label">{seed}</div>
            <div class="metric-value">{metrics_data[seed]['average']:.1f}%</div>
            <div style="font-size: 0.8rem; color: #666;">
                 {metrics_data[seed]['high_count']} high spots<br>
                 {metrics_data[seed]['risk_level']} risk
            </div>
        </div>
        """, unsafe_allow_html=True)

# Detection Map
st.markdown('<h3 class="section-header"> Farm Detection Map</h3>', unsafe_allow_html=True)
map_fig = create_detection_map(detection_df)
st.plotly_chart(map_fig, use_container_width=True)

# Charts and Analysis - First Row
col1, col2 = st.columns(2)

with col1:
    st.markdown('<h3 class="section-header"> Seed Distribution Analysis</h3>', unsafe_allow_html=True)
    dist_fig = create_seed_distribution_chart(detection_df)
    st.plotly_chart(dist_fig, use_container_width=True)

with col2:
    st.markdown('<h3 class="section-header"> Risk Analysis</h3>', unsafe_allow_html=True)
    risk_fig = create_risk_analysis(detection_df)
    st.plotly_chart(risk_fig, use_container_width=True)

# Heatmaps Section
st.markdown('<h3 class="section-header"> Detection Heatmaps - All Seed Types</h3>', unsafe_allow_html=True)
heatmap_fig = create_heatmaps(detection_df)
st.plotly_chart(heatmap_fig, use_container_width=True)

# Correlation Analysis
st.markdown('<h3 class="section-header"> Correlation Analysis</h3>', unsafe_allow_html=True)
st.markdown("""
<p style="font-size: 1rem; color: #555; margin-bottom: 1rem;">
This heatmap shows how different weed seed types correlate with each other. 
Positive correlation (blue) indicates they tend to appear together, while negative correlation (red) suggests they avoid the same areas.
</p>
""", unsafe_allow_html=True)
corr_fig = create_correlation_heatmap(detection_df)
st.plotly_chart(corr_fig, use_container_width=True)

# Weed Seed Information
st.markdown('<h3 class="section-header"> Weed Seed Information & Control Measures</h3>', unsafe_allow_html=True)

# Create tabs for each weed seed
tabs = st.tabs([f"**{seed}**" for seed in WEED_SEEDS])

for i, seed in enumerate(WEED_SEEDS):
    with tabs[i]:
        info = WEED_SEED_INFO[seed]
        col1, col2, col3 = st.columns([1, 1, 2])
        
        with col1:
            st.metric("Risk Level", info["risk_level"])
        with col2:
            avg_detection = detection_df[seed].mean()
            st.metric("Avg Detection", f"{avg_detection:.1f}%")
        with col3:
            st.markdown(f"""
            **Impact:** {info["impact"]}  
            **Control Measure:** {info["control"]}
            """)

# Detailed Data Section
st.markdown('<h3 class="section-header"> Detailed Detection Data</h3>', unsafe_allow_html=True)

# Show sample data with all seeds
display_columns = ['point_id', 'latitude', 'longitude', 'risk_level', 'avg_intensity'] + WEED_SEEDS
display_df = detection_df[display_columns].head(25)

# Format the dataframe for display
def style_dataframe(df):
    return df.style.format({
        'latitude': '{:.6f}',
        'longitude': '{:.6f}',
        'avg_intensity': '{:.1f}%',
        **{seed: '{:.1f}%' for seed in WEED_SEEDS}
    }).background_gradient(subset=WEED_SEEDS, cmap='YlOrRd')

styled_df = style_dataframe(display_df)
st.dataframe(styled_df, use_container_width=True)

# Summary statistics for all seeds
st.markdown('<h3 class="section-header"> Comprehensive Detection Statistics</h3>', unsafe_allow_html=True)
summary_data = []
for seed in WEED_SEEDS:
    seed_data = detection_df[seed]
    summary_data.append({
        'Weed Seed': seed,
        'Risk Level': WEED_SEED_INFO[seed]["risk_level"],
        'Average (%)': seed_data.mean(),
        'Maximum (%)': seed_data.max(),
        'Std Dev (%)': seed_data.std(),
        'High Detection Points': (seed_data > 70).sum(),
        'Affected Area (%)': (seed_data > 10).sum() / len(seed_data) * 100
    })

summary_df = pd.DataFrame(summary_data)

def style_summary_df(df):
    return df.style.format({
        'Average (%)': '{:.1f}',
        'Maximum (%)': '{:.1f}',
        'Std Dev (%)': '{:.1f}',
        'Affected Area (%)': '{:.1f}%'
    }).background_gradient(subset=['Average (%)', 'Affected Area (%)'], cmap='YlOrRd')

styled_summary_df = style_summary_df(summary_df)
st.dataframe(styled_summary_df, use_container_width=True)

# Footer with enhanced information
st.markdown("---")
footer_col1, footer_col2, footer_col3 = st.columns(3)

with footer_col1:
    st.markdown("** Weed Seed Detection System**")
    st.markdown("Advanced AI-powered detection and analysis")

with footer_col2:
    st.markdown("** Next Survey**")
    st.markdown(f"{VILLAGE_DATA['next_survey']}")

with footer_col3:
    st.markdown("** Data Info**")
    st.markdown("Synthetic data for demonstration purposes")

st.markdown("""
<div style="text-align: center; margin-top: 2rem; padding: 1rem; background-color: #f1f8e9; border-radius: 10px;">
    <p style="margin: 0; color: #558b2f; font-weight: 500;">
         Farm Management Dashboard | Real-time Weed Detection & Analysis | Precision Agriculture Solution
    </p>
</div>
""", unsafe_allow_html=True)