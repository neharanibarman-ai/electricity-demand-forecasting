import { useCallback, useEffect, useState } from "react";
import {
  CloudSun, Thermometer, Droplets, Wind, CloudRain, Clock3,
  MapPin, Activity, RefreshCw, AlertCircle, Database
} from "lucide-react";
import {
  ResponsiveContainer, LineChart, Line, CartesianGrid, XAxis, YAxis, Tooltip
} from "recharts";

const API_BASE = import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000/api";

function formatTime(value) {
  if (!value) return "—";
  return new Date(value).toLocaleTimeString("en-IN", { hour: "2-digit", minute: "2-digit" });
}

function WeatherDashboard() {
  const [current, setCurrent] = useState(null);
  const [forecast, setForecast] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  const loadWeather = useCallback(async () => {
    setLoading(true);
    setError("");
    try {
      const [currentResponse, forecastResponse] = await Promise.all([
        fetch(`${API_BASE}/weather/current`),
        fetch(`${API_BASE}/weather/forecast?hours=24`)
      ]);
      if (!currentResponse.ok) throw new Error(`Current weather request failed (${currentResponse.status})`);
      if (!forecastResponse.ok) throw new Error(`Forecast request failed (${forecastResponse.status})`);
      const currentData = await currentResponse.json();
      const forecastData = await forecastResponse.json();
      setCurrent(currentData);
      setForecast(forecastData.forecast || []);
    } catch (err) {
      setError(err.message || "Unable to load weather data. Check that the backend is running.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => { loadWeather(); }, [loadWeather]);

  const metrics = [
    { label: "Temperature", value: current?.temperature_c, unit: "°C", icon: Thermometer },
    { label: "Humidity", value: current?.humidity_percent, unit: "%", icon: Droplets },
    { label: "Wind Speed", value: current?.wind_speed_kmh, unit: "km/h", icon: Wind },
    { label: "Precipitation", value: current?.precipitation_mm, unit: "mm", icon: CloudRain },
  ];

  const chartData = forecast.map((item) => ({
    time: formatTime(item.time),
    temperature: item.temperature_c,
    humidity: item.humidity_percent,
    rainChance: item.precipitation_probability_percent,
  }));

  return (
    <div className="page electra-page">
      <div className="page-heading-row">
        <div>
          <div className="electra-eyebrow"><CloudSun size={16} /> WEATHER INTELLIGENCE</div>
          <h2>Weather Dashboard</h2>
          <p>Current weather observations and upcoming conditions for Guwahati, Assam.</p>
        </div>
        <button className="primary-button" onClick={loadWeather} disabled={loading}>
          <RefreshCw size={16} className={loading ? "weather-spin" : ""} />
          {loading ? "Refreshing..." : "Refresh weather"}
        </button>
      </div>

      <div className="electra-data-notice">
        <AlertCircle size={18} />
        <div>
          <strong>Weather is an external input, not an ELECTRA demand prediction</strong>
          <p>Current conditions and hourly forecasts are supplied by Open-Meteo. They are separate from the historical GEFCom2014 weather features used in research experiments.</p>
        </div>
      </div>

      {error && <div className="electra-data-notice weather-error"><AlertCircle size={18}/><div><strong>Weather data unavailable</strong><p>{error}</p></div></div>}

      <section className="electra-weather-hero">
        <div className="electra-weather-hero-main">
          <div className="electra-weather-location"><MapPin size={15}/><span>{current?.location || "Guwahati, Assam, India"}</span></div>
          <div className="electra-weather-condition">
            <CloudSun size={48}/>
            <div><strong>{current?.temperature_c != null ? `${current.temperature_c}°C` : "—"}</strong><span>{current?.condition || (loading ? "Loading current conditions..." : "Conditions unavailable")}</span></div>
          </div>
          <p>{current?.observed_at ? `Observation time: ${current.observed_at.replace("T", " ")}` : "Waiting for weather observation."}</p>
        </div>
        <div className="electra-weather-hero-side">
          <span>DATA SOURCE</span><strong>{current?.source || "Open-Meteo"}</strong>
          <small>{current?.retrieved_at ? `Retrieved ${new Date(current.retrieved_at).toLocaleString("en-IN")}` : "Not yet retrieved"}</small>
          <div className="electra-source-indicator"><span/>{current ? "Connected" : loading ? "Connecting" : "Unavailable"}</div>
        </div>
      </section>

      <div className="electra-section-title"><div><h3>Current Weather Overview</h3><p>Latest available meteorological measurements</p></div><span className="electra-chart-tag">EXTERNAL OBSERVATIONS</span></div>
      <section className="electra-summary-grid">
        {metrics.map(({label,value,unit,icon:Icon}) => (
          <div className="electra-summary-card" key={label}>
            <div className="electra-summary-icon"><Icon size={20}/></div>
            <span>{label}</span>
            <strong>{value == null ? "—" : Number(value).toFixed(1)}<small className="electra-unit">{unit}</small></strong>
            <small>{label === "Temperature" ? "2 m air temperature" : label === "Humidity" ? "Relative humidity" : label === "Wind Speed" ? "10 m wind speed" : "Current precipitation"}</small>
          </div>
        ))}
      </section>

      <section className="electra-panel">
        <div className="electra-panel-heading"><div><h3>Next 24 Hours</h3><p>Hourly weather forecast for Guwahati</p></div><Clock3 size={19}/></div>
        {forecast.length ? (
          <div className="electra-table-wrap">
            <table className="electra-weather-table">
              <thead><tr><th>Time</th><th>Condition</th><th>Temp (°C)</th><th>Humidity (%)</th><th>Rain chance (%)</th><th>Wind (km/h)</th></tr></thead>
              <tbody>{forecast.map((item) => <tr key={item.time}><td>{formatTime(item.time)}</td><td>{item.condition}</td><td>{item.temperature_c ?? "—"}</td><td>{item.humidity_percent ?? "—"}</td><td>{item.precipitation_probability_percent ?? "—"}</td><td>{item.wind_speed_kmh ?? "—"}</td></tr>)}</tbody>
            </table>
          </div>
        ) : <div className="electra-empty-chart"><CloudSun size={28}/><strong>{loading ? "Loading forecast..." : "Forecast unavailable"}</strong><span>{error || "Hourly weather values will appear here when the provider responds."}</span></div>}
      </section>

      <section className="electra-panel">
        <div className="electra-panel-heading"><div><h3>Temperature Trend</h3><p>Hourly forecast temperature (°C)</p></div><Activity size={19}/></div>
        <div style={{width:"100%",height:280}}>
          {chartData.length ? <ResponsiveContainer><LineChart data={chartData}><CartesianGrid strokeDasharray="3 3" stroke="#263449"/><XAxis dataKey="time" minTickGap={28} stroke="#94a3b8"/><YAxis stroke="#94a3b8"/><Tooltip contentStyle={{background:"#111c2e",border:"1px solid #334155",borderRadius:8}}/><Line type="monotone" dataKey="temperature" name="Temperature °C" stroke="#38bdf8" strokeWidth={2} dot={false}/></LineChart></ResponsiveContainer> : <div className="electra-empty-chart"><Database size={26}/><strong>{loading ? "Loading chart..." : "No trend data"}</strong></div>}
        </div>
      </section>

      <div className="electra-page-footnote"><InfoIcon/><span>Provider: Open-Meteo. Location: Guwahati, Assam. Weather API timestamps use Asia/Kolkata. These readings are not historical GEFCom2014 observations.</span></div>
    </div>
  );
}

function InfoIcon() { return <AlertCircle size={14}/>; }
export default WeatherDashboard;
