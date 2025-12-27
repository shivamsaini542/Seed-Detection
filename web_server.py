from flask import Flask, render_template, jsonify
import os
import csv

app = Flask(__name__)

@app.route("/")
def index():
    # open gps_data.html by default
    return render_template("gps_data.html")

@app.route("/yieldmap")
def yieldmap():
    # optional route to open yield_map.html manually
    return render_template("yield_map.html")

@app.route("/gps_data")
def gps_data():
    csv_filename = "gps_log.csv"
    data = []
    if os.path.exists(csv_filename):
        with open(csv_filename, "r") as f:
            reader = csv.DictReader(f)
            data = list(reader)
    return jsonify(data)

def start_webapp():
    print("Starting Flask web server...")
    app.run(host="0.0.0.0", port=5000, debug=False)
