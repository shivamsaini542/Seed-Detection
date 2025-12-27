import pandas as pd
import plotly.graph_objs as go
from plotly.offline import plot

# ---------- Read GPS Data ----------
data = pd.read_csv("gps_data.csv")

# Ensure numeric precision
data["Latitude"] = data["Latitude"].astype(float).round(8)
data["Longitude"] = data["Longitude"].astype(float).round(8)

# ---------- Create Plotly Scatter Map ----------
trace = go.Scattermapbox(
    lat=data["Latitude"],
    lon=data["Longitude"],
    mode="markers+lines",
    marker=dict(size=9, color="red"),
    text=[f"Lat: {lat:.8f}, Lon: {lon:.8f}" for lat, lon in zip(data["Latitude"], data["Longitude"])],
    hoverinfo="text"
)

layout = go.Layout(
    mapbox=dict(
        style="open-street-map",
        center=dict(lat=data["Latitude"].mean(), lon=data["Longitude"].mean()),
        zoom=15
    ),
    title="High Precision GPS Path Visualization",
    autosize=True,
    hovermode="closest"
)

fig = go.Figure(data=[trace], layout=layout)

# ---------- Save to HTML ----------
plot(fig, filename="gps_map.html", auto_open=False, include_plotlyjs='cdn')

# ---------- Append Control Panel (from your provided HTML) ----------
with open("gps_map.html", "r", encoding="utf-8") as f:
    map_html = f.read()

# Replace <body> content with your control panel HTML while preserving Plotly map
gps_map_html = """<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8" />
    <title>Crop Field GPS Map</title>
    <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
    <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/bootstrap@5.2.2/dist/css/bootstrap.min.css"/>
    <style>
        html, body {
            width: 100%%;
            height: 100%%;
            margin: 0;
            padding: 0;
        }
        #map-container {
            width: 100%%;
            height: 100%%;
        }
        #control-panel {
            position: absolute;
            top: 10px;
            right: 10px;
            z-index: 1000;
            background: white;
            padding: 15px;
            border-radius: 5px;
            box-shadow: 0 0 10px rgba(0,0,0,0.2);
            max-width: 300px;
        }
        .yield-legend {
            margin-top: 10px;
            padding: 10px;
            background: white;
            border-radius: 5px;
            box-shadow: 0 0 5px rgba(0,0,0,0.1);
        }
        .legend-item {
            display: flex;
            align-items: center;
            margin-bottom: 5px;
        }
        .legend-color {
            width: 20px;
            height: 20px;
            margin-right: 8px;
            border-radius: 50%%;
        }
        .yield-high { background-color: green; }
        .yield-mid { background-color: orange; }
        .yield-low { background-color: red; }
        .yield-none { background-color: blue; }
        .delete-btn { margin-top: 10px; width: 100%%; }
    </style>
</head>
<body>
    <div id="map-container">
        %s
        <div id="control-panel">
            <h5>Crop Field Yield Monitor</h5>
            <div class="mb-3">
                <label for="yield-level" class="form-label">Yield Level:</label>
                <select id="yield-level" class="form-select">
                    <option value="high">High Yield</option>
                    <option value="mid">Mid Yield</option>
                    <option value="low">Low Yield</option>
                    <option value="none">No Detection</option>
                </select>
            </div>
            <button id="add-point-btn" class="btn btn-primary w-100">Add Yield Point</button>
            <button id="delete-points-btn" class="btn btn-danger delete-btn">Delete All Points</button>
            <div class="yield-legend">
                <h6>Yield Legend</h6>
                <div class="legend-item"><div class="legend-color yield-high"></div><span>High Yield</span></div>
                <div class="legend-item"><div class="legend-color yield-mid"></div><span>Mid Yield</span></div>
                <div class="legend-item"><div class="legend-color yield-low"></div><span>Low Yield</span></div>
                <div class="legend-item"><div class="legend-color yield-none"></div><span>No Detection</span></div>
            </div>
        </div>
    </div>

<script>
    // Manage dynamic points
    var extraPoints = [];

    document.getElementById("add-point-btn").addEventListener("click", function() {
        var yieldLevel = document.getElementById("yield-level").value;
        var colorMap = {high: 'green', mid: 'orange', low: 'red', none: 'blue'};
        var color = colorMap[yieldLevel] || 'gray';
        alert('Click on a point on the map to add ' + yieldLevel + ' yield marker.');

        var plotElement = document.querySelector('div.plotly');
        plotElement.on('plotly_click', function(data) {
            var lat = data.points[0].lat;
            var lon = data.points[0].lon;
            extraPoints.push({lat: lat, lon: lon, level: yieldLevel});

            Plotly.addTraces(plotElement, {
                type: 'scattermapbox',
                lat: [lat],
                lon: [lon],
                mode: 'markers',
                marker: {size: 12, color: color},
                text: 'Yield: ' + yieldLevel + '<br>Lat: ' + lat.toFixed(8) + '<br>Lon: ' + lon.toFixed(8)
            });
        });
    });

    document.getElementById("delete-points-btn").addEventListener("click", function() {
        if (confirm("Delete all added points?")) {
            location.reload();
        }
    });
</script>
</body>
</html>
""" % map_html

with open("gps_map.html", "w", encoding="utf-8") as f:
    f.write(gps_map_html)

print("✅ gps_map.html created successfully with high-precision GPS data and control panel.")
