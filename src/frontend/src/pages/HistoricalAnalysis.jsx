import { useEffect, useState } from "react";
import {
  Activity,
  CalendarDays,
  Clock3,
  Database,
  Thermometer,
  Droplets,
  TrendingUp,
  BarChart3,
  Info,
  RefreshCw,
  Brain,
  CheckCircle2,
  AlertCircle,
} from "lucide-react";

import {
  ResponsiveContainer,
  LineChart,
  Line,
  BarChart,
  Bar,
  CartesianGrid,
  XAxis,
  YAxis,
  Tooltip,
  Legend,
  ScatterChart,
  Scatter,
  ZAxis,
} from "recharts";

const API_BASE =
  import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000/api";

const DEFAULT_ORIGIN = "2011-02-15T12:00";

const analysisSections = [
  {
    title: "Electricity Consumption",
    description: "Hourly load consumption across the selected historical period.",
    icon: Activity,
  },
  {
    title: "Daily & Weekly Patterns",
    description: "Understand recurring demand patterns by hour and day of week.",
    icon: Clock3,
  },
  {
    title: "Seasonal Distribution",
    description: "Explore changes in electricity demand across seasons and months.",
    icon: CalendarDays,
  },
  {
    title: "Load Distribution",
    description: "Examine the distribution, variability and concentration of load.",
    icon: BarChart3,
  },
];

function EmptyChart({
  message = "Historical data visualization will appear here.",
}) {
  return (
    <div className="electra-empty-chart">
      <div className="electra-empty-icon">
        <Activity size={25} />
      </div>
      <strong>Visualization not available yet</strong>
      <span>{message}</span>
      <small>Waiting for the required analysis API</small>
    </div>
  );
}

function formatNumber(value, digits = 2) {
  if (value === null || value === undefined || value === "") {
    return "—";
  }

  const number = Number(value);

  return Number.isFinite(number) ? number.toFixed(digits) : "—";
}

function formatTimestamp(value) {
  if (!value) return "—";

  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return String(value);

  return date.toLocaleString("en-IN", {
    day: "2-digit",
    month: "short",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit",
    hour12: false,
  });
}

function getMetric(metrics, ...keys) {
  if (!metrics) return null;

  for (const key of keys) {
    if (metrics[key] !== undefined && metrics[key] !== null) {
      return metrics[key];
    }
  }

  return null;
}

function HistoricalAnalysis() {
  const [period, setPeriod] = useState("All available data");
  const [origin, setOrigin] = useState(DEFAULT_ORIGIN);
  const [forecastData, setForecastData] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const [consumptionData, setConsumptionData] = useState(null);
  const [consumptionLoading, setConsumptionLoading] = useState(false);
  const [consumptionError, setConsumptionError] = useState("");
  const [patternsData, setPatternsData] = useState(null);
  const [patternsLoading, setPatternsLoading] = useState(false);
  const [patternsError, setPatternsError] = useState("");

  const [seasonalData, setSeasonalData] = useState(null);
  const [seasonalLoading, setSeasonalLoading] = useState(false);
  const [seasonalError, setSeasonalError] = useState("");
  const [weatherAnalysisData, setWeatherAnalysisData] = useState(null);
  const [weatherAnalysisLoading, setWeatherAnalysisLoading] = useState(false);
  const [weatherAnalysisError, setWeatherAnalysisError] = useState("");

  useEffect(() => {
    const controller = new AbortController();

    const fetchConsumption = async () => {
      setConsumptionLoading(true);
      setConsumptionError("");

      try {
        const periodRanges = {
          "2005–2006": {
            start_date: "2005-01-08",
            end_date: "2006-12-31",
          },
          "2007–2008": {
            start_date: "2007-01-01",
            end_date: "2008-12-31",
          },
          "2009–2010": {
            start_date: "2009-01-01",
            end_date: "2010-12-31",
          },
          "2011": {
            start_date: "2011-01-01",
            end_date: "2011-12-01",
          },
        };

        const params = new URLSearchParams({ aggregation: "daily" });
        const selectedRange = periodRanges[period];

        if (selectedRange) {
          params.set("start_date", selectedRange.start_date);
          params.set("end_date", selectedRange.end_date);
        }

        const response = await fetch(
          `${API_BASE}/history/consumption?${params.toString()}`,
          { signal: controller.signal }
        );

        const result = await response.json();

        if (!response.ok) {
          throw new Error(
            result.detail || result.message || "Unable to load historical consumption data."
          );
        }

        setConsumptionData(result);
      } catch (err) {
        if (err.name !== "AbortError") {
          setConsumptionError(
            err.message || "Could not connect to the historical consumption API."
          );
          setConsumptionData(null);
        }
      } finally {
        if (!controller.signal.aborted) {
          setConsumptionLoading(false);
        }
      }
    };

   fetchConsumption();
    
    return () => controller.abort();
  }, [period]);

  useEffect(() => {
    const  controller = new AbortController();

    const fetchPatterns = async () => {
      setPatternsLoading(true);
      setPatternsError("");

      try {
        const response = await fetch(`${API_BASE}/history/patterns`, {
          signal: controller.signal,
        });
        const result = await response.json();

        if (!response.ok) {
          throw new Error(
            result.detail || result.message || "Unable to load daily and weekly demand patterns."
          );
        }

        setPatternsData(result);
      } catch (err) {
        if (err.name !== "AbortError") {
          setPatternsError(
            err.message || "Could not connect to the historical patterns API."
          );
          setPatternsData(null);
        }
      } finally {
        if (!controller.signal.aborted) {
          setPatternsLoading(false);
        }
      }
    };

    fetchPatterns();
    return () => controller.abort();
  }, []);

  // Fetch seasonal load distribution
  useEffect(() => {
    const controller = new AbortController();

    const fetchSeasonalData = async () => {
      setSeasonalLoading(true);
      setSeasonalError("");

      try {
        const response = await fetch(`${API_BASE}/history/seasonal`, {
          signal: controller.signal,
        });
        const result = await response.json();

        if (!response.ok) {
          throw new Error(
            result.detail || result.message || "Unable to load seasonal demand data."
          );
        }

        setSeasonalData(result);
      } catch (err) {
        if (err.name !== "AbortError") {
          setSeasonalError(
            err.message || "Could not connect to the seasonal analysis API."
          );
          setSeasonalData(null);
        }
      } finally {
        if (!controller.signal.aborted) {
          setSeasonalLoading(false);
        }
      }
    };

    fetchSeasonalData();
    return () => controller.abort();
  }, []);

  // Fetch weather-load correlation analysis
    useEffect(() => {
      const controller = new AbortController();

      const fetchWeatherAnalysis = async () => {
        setWeatherAnalysisLoading(true);
        setWeatherAnalysisError("");

        try {
          const response = await fetch(`${API_BASE}/history/weather-analysis`, {
            signal: controller.signal,
          });

          if (!response.ok) {
            throw new Error(`Weather analysis request failed (${response.status})`);
          }

          const result = await response.json();
          setWeatherAnalysisData(result);
        } catch (err) {
          if (err.name !== "AbortError") {
            setWeatherAnalysisError(err.message || "Failed to load weather analysis.");
          }
        } finally {
          if (!controller.signal.aborted) {
            setWeatherAnalysisLoading(false);
          }
        }
      };

      fetchWeatherAnalysis();
      return () => controller.abort();
    }, []);

  const runHistoricalForecast = async () => {
    if (!origin) {
      setError("Please select a historical forecast date and time.");
      return;
    }

    setLoading(true);
    setError("");
    setForecastData(null);

    try {
      const selectedOrigin = origin.replace("T", " ");
      const response = await fetch(
        `${API_BASE}/history/forecast?origin=${encodeURIComponent(selectedOrigin)}`
      );

      const result = await response.json();

      if (!response.ok) {
        throw new Error(
          result.detail || result.message || "Unable to generate the historical forecast."
        );
      }

      setForecastData(result);
    } catch (err) {
      setError(
        err.message ||
          "Could not connect to the historical forecasting API. Check whether the backend is running."
      );
    } finally {
      setLoading(false);
    }
  };

  const historyRows = Array.isArray(forecastData?.history)
    ? forecastData.history
    : [];

  const predictionRows = Array.isArray(forecastData?.predictions)
    ? forecastData.predictions
    : [];

  const historicalChartData = historyRows.map((item) => ({
    time: item.timestamp || item.datetime || item.time,
    load: Number(item.load ?? item.LOAD ?? item.value),
  }));

  const predictionChartData = predictionRows.map((item) => ({
    time: item.timestamp || item.datetime || item.time,
    predicted: Number(item.predicted_load),
    actual:
      item.actual_load === null || item.actual_load === undefined
        ? null
        : Number(item.actual_load),
  }));

  const metrics = forecastData?.metrics || {};

  const mae = getMetric(metrics, "mae", "MAE");
  const rmse = getMetric(metrics, "rmse", "RMSE");
  const mape = getMetric(metrics, "mape_percent", "mape", "MAPE");
  const smape = getMetric(metrics, "smape_percent", "smape", "sMAPE", "SMAPE");
  const r2 = getMetric(metrics, "r2", "R2", "r_squared");

  return (
    <div className="page electra-page">
      <div className="page-heading-row">
        <div>
          <div className="electra-eyebrow">
            <Activity size={15} />
            HISTORICAL DATA EXPLORER
          </div>
          <h2>Historical Analysis</h2>
          <p>
            Explore electricity consumption patterns, historical load
            behaviour and the performance of the trained forecasting model.
          </p>
        </div>

        <div className="electra-status-pill">
          <Database size={15} />
          Research Dataset
        </div>
      </div>

      <div className="electra-data-notice">
        <Info size={18} />
        <div>
          <strong>Dataset information</strong>
          <p>
            The research dataset is based on historical GEFCom2014 data
            covering January 2005 to December 2011. This page performs
            retrospective forecasting using historical observations. Live
            electricity demand data is not connected.
          </p>
        </div>
      </div>

      <section className="electra-filter-panel">
        <div>
          <label htmlFor="historical-period">Analysis period</label>
          <select
            id="historical-period"
            value={period}
            onChange={(event) => setPeriod(event.target.value)}
          >
            <option>All available data</option>
            <option>2005–2006</option>
            <option>2007–2008</option>
            <option>2009–2010</option>
            <option>2011</option>
          </select>
        </div>

        <div className="electra-filter-caption">
          <CalendarDays size={16} />
          <span>Historical research period</span>
        </div>
      </section>

      <section className="electra-summary-grid">
        <div className="electra-summary-card">
          <div className="electra-summary-icon">
            <Database size={20} />
          </div>
          <span>Dataset</span>
          <strong>GEFCom2014</strong>
          <small>Electricity load forecasting</small>
        </div>

        <div className="electra-summary-card">
          <div className="electra-summary-icon">
            <Clock3 size={20} />
          </div>
          <span>Time resolution</span>
          <strong>Hourly</strong>
          <small>Time-series observations</small>
        </div>

        <div className="electra-summary-card">
          <div className="electra-summary-icon">
            <CalendarDays size={20} />
          </div>
          <span>Data coverage</span>
          <strong>2005–2011</strong>
          <small>Historical dataset period</small>
        </div>

        <div className="electra-summary-card">
          <div className="electra-summary-icon">
            <TrendingUp size={20} />
          </div>
          <span>Forecast setup</span>
          <strong>168 → 24</strong>
          <small>Hours of input and output</small>
        </div>
      </section>

      {/* Historical model inference */}
      <section className="electra-panel">
        <div className="electra-panel-heading">
          <div>
            <div className="electra-eyebrow">
              <Brain size={14} />
              TRAINED MODEL INFERENCE
            </div>
            <h3>Historical 24-Hour Demand Forecast</h3>
            <p>
              Select a historical forecast origin to run the E1_S42 model
              against the preceding 168 hours of observations.
            </p>
          </div>
          <span className="electra-chart-tag">LSTM · E1_S42</span>
        </div>

        <div className="electra-forecast-controls">
          <div className="electra-origin-input">
            <label htmlFor="forecast-origin">
              Historical forecast origin
            </label>
            <input
              id="forecast-origin"
              type="datetime-local"
              value={origin}
              min="2005-01-15T00:00"
              max="2011-11-30T00:00"
              onChange={(event) => setOrigin(event.target.value)}
            />
            <small>
              The selected time is the final hour of the 168-hour input window.
            </small>
          </div>

          <button
            type="button"
            className="electra-forecast-button"
            onClick={runHistoricalForecast}
            disabled={loading}
          >
            {loading ? (
              <>
                <RefreshCw size={16} className="electra-spin" />
                Running model...
              </>
            ) : (
              <>
                <TrendingUp size={16} />
                Generate 24-Hour Forecast
              </>
            )}
          </button>
        </div>

        {error && (
          <div className="electra-forecast-error">
            <AlertCircle size={17} />
            <span>{error}</span>
          </div>
        )}

        {forecastData && (
          <div className="electra-forecast-result">
            <div className="electra-result-notice">
              <CheckCircle2 size={17} />
              <div>
                <strong>Historical forecast generated successfully</strong>
                <span>
                  Model: {forecastData.metadata?.model || "E1_S42"} ·
                  Forecast origin:{" "}
                  {formatTimestamp(
                    forecastData.metadata?.origin || origin
                  )}
                </span>
              </div>
            </div>

            <div className="electra-metric-grid">
              {[
                { label: "MAE", value: mae, suffix: "" },
                { label: "RMSE", value: rmse, suffix: "" },
                { label: "MAPE", value: mape, suffix: "%" },
                { label: "sMAPE", value: smape, suffix: "%" },
                { label: "R² Score", value: r2, suffix: "" },
              ].map((metric) => (
                <div className="electra-metric-card" key={metric.label}>
                  <span>{metric.label}</span>
                  <strong>
                    {formatNumber(metric.value)}
                    {metric.value !== null ? metric.suffix : ""}
                  </strong>
                </div>
              ))}
            </div>

            <div className="electra-panel-heading electra-subheading">
              <div>
                <h3>168-Hour Historical Input</h3>
                <p>Load observations supplied to the model</p>
              </div>
              <span className="electra-chart-tag">INPUT WINDOW</span>
            </div>

            <div className="electra-chart-area electra-live-chart">
              {historicalChartData.length > 0 ? (
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={historicalChartData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#263449" />
                    <XAxis
                      dataKey="time"
                      tick={{ fill: "#94a3b8", fontSize: 10 }}
                      tickFormatter={(value) =>
                        value ? String(value).slice(5, 16) : ""
                      }
                      minTickGap={35}
                    />
                    <YAxis
                      tick={{ fill: "#94a3b8", fontSize: 11 }}
                      width={55}
                    />
                    <Tooltip
                      contentStyle={{
                        background: "#111c2e",
                        border: "1px solid #334155",
                        borderRadius: 8,
                        color: "#e2e8f0",
                      }}
                    />
                    <Line
                      type="monotone"
                      dataKey="load"
                      name="Historical load"
                      stroke="#38bdf8"
                      strokeWidth={2}
                      dot={false}
                    />
                  </LineChart>
                </ResponsiveContainer>
              ) : (
                <EmptyChart message="No historical input observations were returned by the API." />
              )}
            </div>

            <div className="electra-panel-heading electra-subheading">
              <div>
                <h3>Actual vs Predicted Demand</h3>
                <p>Comparison across the next 24 hours</p>
              </div>
              <span className="electra-chart-tag">24-HOUR OUTPUT</span>
            </div>

            <div className="electra-chart-area electra-live-chart">
              {predictionChartData.length > 0 ? (
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={predictionChartData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#263449" />
                    <XAxis
                      dataKey="time"
                      tick={{ fill: "#94a3b8", fontSize: 10 }}
                      tickFormatter={(value) =>
                        value ? String(value).slice(5, 16) : ""
                      }
                      minTickGap={25}
                    />
                    <YAxis
                      tick={{ fill: "#94a3b8", fontSize: 11 }}
                      width={55}
                    />
                    <Tooltip
                      labelFormatter={formatTimestamp}
                      contentStyle={{
                        background: "#111c2e",
                        border: "1px solid #334155",
                        borderRadius: 8,
                        color: "#e2e8f0",
                      }}
                    />
                    <Legend />
                    <Line
                      type="monotone"
                      dataKey="actual"
                      name="Actual demand"
                      stroke="#34d399"
                      strokeWidth={2}
                      dot={{ r: 2 }}
                      connectNulls={false}
                    />
                    <Line
                      type="monotone"
                      dataKey="predicted"
                      name="Predicted demand"
                      stroke="#a78bfa"
                      strokeWidth={2}
                      dot={{ r: 2 }}
                    />
                  </LineChart>
                </ResponsiveContainer>
              ) : (
                <EmptyChart message="The API did not return forecast values." />
              )}
            </div>

            <div className="electra-panel-heading electra-subheading">
              <div>
                <h3>Hourly Forecast Results</h3>
                <p>Actual demand, model prediction and absolute error</p>
              </div>
            </div>

            <div className="electra-table-wrapper">
              <table className="electra-forecast-table">
                <thead>
                  <tr>
                    <th>Forecast time</th>
                    <th>Predicted load</th>
                    <th>Actual load</th>
                    <th>Absolute error</th>
                  </tr>
                </thead>
                <tbody>
                  {predictionRows.map((item, index) => (
                    <tr key={item.timestamp || item.datetime || index}>
                      <td>
                        {formatTimestamp(
                          item.timestamp || item.datetime || item.time
                        )}
                      </td>
                      <td>{formatNumber(item.predicted_load)}</td>
                      <td>{formatNumber(item.actual_load)}</td>
                      <td>{formatNumber(item.absolute_error)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div className="electra-result-footnote">
              <Info size={15} />
              <span>
                This is a retrospective evaluation: actual future load is
                available for comparison because the selected period is
                historical. It is not a live forecast for Assam. Load values
                are reported in the dataset's original units.
              </span>
            </div>
          </div>
        )}
      </section>

      {/* Historical consumption analytics */}
      <section className="electra-panel">
        <div className="electra-panel-heading">
          <div>
            <h3>Historical Electricity Consumption</h3>
            <p>Daily average, minimum and maximum load over the selected period</p>
          </div>
          <span className="electra-chart-tag">LOAD ANALYSIS</span>
        </div>

        {consumptionLoading && (
          <div className="electra-chart-area">
            <EmptyChart message="Loading historical consumption data..." />
          </div>
        )}

        {consumptionError && (
          <div className="electra-forecast-error">
            <AlertCircle size={17} />
            <span>{consumptionError}</span>
          </div>
        )}

        {!consumptionLoading && !consumptionError && consumptionData && (
          <>
            <div className="electra-metric-grid">
              {[
                {
                  label: "Average Load",
                  value: consumptionData.statistics?.average_load,
                },
                {
                  label: "Minimum Load",
                  value: consumptionData.statistics?.minimum_load,
                },
                {
                  label: "Maximum Load",
                  value: consumptionData.statistics?.maximum_load,
                },
                {
                  label: "Data Points",
                  value: consumptionData.statistics?.data_points,
                  digits: 0,
                },
              ].map((metric) => (
                <div className="electra-metric-card" key={metric.label}>
                  <span>{metric.label}</span>
                  <strong>
                    {formatNumber(metric.value, metric.digits ?? 2)}
                  </strong>
                </div>
              ))}
            </div>

            <div className="electra-chart-area electra-live-chart">
              {Array.isArray(consumptionData.series) &&
              consumptionData.series.length > 0 ? (
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={consumptionData.series}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#263449" />
                    <XAxis
                      dataKey="time"
                      tick={{ fill: "#94a3b8", fontSize: 10 }}
                      tickFormatter={(value) =>
                        value ? String(value).slice(0, 10) : ""
                      }
                      minTickGap={35}
                    />
                    <YAxis
                      tick={{ fill: "#94a3b8", fontSize: 11 }}
                      width={55}
                    />
                    <Tooltip
                      labelFormatter={formatTimestamp}
                      formatter={(value, name) => [
                        formatNumber(value),
                        name,
                      ]}
                      contentStyle={{
                        background: "#111c2e",
                        border: "1px solid #334155",
                        borderRadius: 8,
                        color: "#e2e8f0",
                      }}
                    />
                    <Legend />
                    <Line
                      type="monotone"
                      dataKey="load"
                      name="Average Load"
                      stroke="#38bdf8"
                      strokeWidth={2}
                      dot={false}
                    />
                    <Line
                      type="monotone"
                      dataKey="min_load"
                      name="Minimum Load"
                      stroke="#34d399"
                      strokeWidth={1.5}
                      dot={false}
                    />
                    <Line
                      type="monotone"
                      dataKey="max_load"
                      name="Maximum Load"
                      stroke="#f59e0b"
                      strokeWidth={1.5}
                      dot={false}
                    />
                  </LineChart>
                </ResponsiveContainer>
              ) : (
                <EmptyChart message="No consumption observations were returned for this period." />
              )}
            </div>

            <div className="electra-result-footnote">
              <Info size={15} />
              <span>
                {consumptionData.note ||
                  "Historical electricity consumption observations from GEFCom2014."}
              </span>
            </div>
          </>
        )}
      </section>

      <div className="electra-two-column">
        <section className="electra-panel">
          <div className="electra-panel-heading">
            <div>
              <h3>Daily & Weekly Patterns</h3>
              <p>Average demand by hour of day and day of week</p>
            </div>
            <Clock3 size={19} />
          </div>

          {patternsLoading && (
            <div className="electra-chart-area electra-chart-compact electra-pattern-chart">
              <EmptyChart message="Loading hourly and weekly demand profiles..." />
            </div>
          )}

          {patternsError && (
            <div className="electra-forecast-error">
              <AlertCircle size={17} />
              <span>{patternsError}</span>
            </div>
          )}

          {!patternsLoading && !patternsError && patternsData && (
            <>
              <div className="electra-metric-grid">
                {[
                  {
                    label: "Peak Demand Hour",
                    value: patternsData.insights?.peak_hour?.label || "—",
                  },
                  {
                    label: "Lowest Demand Hour",
                    value: patternsData.insights?.lowest_hour?.label || "—",
                  },
                  {
                    label: "Peak Demand Day",
                    value: patternsData.insights?.peak_day?.day || "—",
                  },
                  {
                    label: "Lowest Demand Day",
                    value: patternsData.insights?.lowest_day?.day || "—",
                  },
                ].map((metric) => (
                  <div className="electra-metric-card" key={metric.label}>
                    <span>{metric.label}</span>
                    <strong>{metric.value}</strong>
                  </div>
                ))}
              </div>

              <div className="electra-panel-heading electra-subheading">
                <div>
                  <h3>Average Demand by Hour</h3>
                  <p>Mean load for each hour across the dataset</p>
                </div>
              </div>
              <div className="electra-chart-area electra-chart-compact electra-pattern-chart">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={patternsData.hourly_profile || []}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#263449" />
                    <XAxis
                      dataKey="label"
                      tick={{ fill: "#94a3b8", fontSize: 10 }}
                      interval={2}
                    />
                    <YAxis tick={{ fill: "#94a3b8", fontSize: 10 }} width={45} />
                    <Tooltip
                      formatter={(value) => [formatNumber(value), "Average load"]}
                      contentStyle={{
                        background: "#111c2e",
                        border: "1px solid #334155",
                        borderRadius: 8,
                        color: "#e2e8f0",
                      }}
                    />
                    <Line
                      type="monotone"
                      dataKey="average_load"
                      name="Average load"
                      stroke="#38bdf8"
                      strokeWidth={2}
                      dot={{ r: 3 }}
                    />
                  </LineChart>
                </ResponsiveContainer>
              </div>

              <div className="electra-panel-heading electra-subheading">
                <div>
                  <h3>Average Demand by Weekday</h3>
                  <p>Mean load grouped from Monday to Sunday</p>
                </div>
              </div>
              <div className="electra-chart-area electra-chart-compact electra-pattern-chart">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={patternsData.weekly_profile || []}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#263449" />
                    <XAxis dataKey="day" tick={{ fill: "#94a3b8", fontSize: 10 }} />
                    <YAxis tick={{ fill: "#94a3b8", fontSize: 10 }} width={45} />
                    <Tooltip
                      formatter={(value) => [formatNumber(value), "Average load"]}
                      contentStyle={{
                        background: "#111c2e",
                        border: "1px solid #334155",
                        borderRadius: 8,
                        color: "#e2e8f0",
                      }}
                    />
                    <Bar dataKey="average_load" name="Average load" fill="#a78bfa" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>

              <div className="electra-result-footnote">
                <Info size={15} />
                <span>{patternsData.note}</span>
              </div>
            </>
          )}
        </section>

        <section className="electra-panel">
          <div className="electra-panel-heading">
            <div>
              <h3>Seasonal Load Distribution</h3>
              <p>Monthly and seasonal demand behaviour</p>
            </div>
            <span className="electra-chart-tag">SEASONAL ANALYSIS</span>
          </div>

          {seasonalLoading && (
            <div className="electra-chart-area electra-chart-compact">
              <EmptyChart message="Loading seasonal demand data..." />
            </div>
          )}

          {seasonalError && (
            <div className="electra-forecast-error">
              <AlertCircle size={17} />
              <span>{seasonalError}</span>
            </div>
          )}

          {!seasonalLoading && !seasonalError && seasonalData && (
            <>
              <div className="electra-metric-grid">
                {[
                  {
                    label: "Peak Demand Month",
                    value: seasonalData.insights?.peak_month?.month_name || "—",
                  },
                  {
                    label: "Lowest Demand Month",
                    value: seasonalData.insights?.lowest_month?.month_name || "—",
                  },
                  {
                    label: "Peak Season",
                    value: seasonalData.insights?.peak_season?.season || "—",
                  },
                  {
                    label: "Lowest Season",
                    value: seasonalData.insights?.lowest_season?.season || "—",
                  },
                ].map((metric) => (
                  <div className="electra-metric-card" key={metric.label}>
                    <span>{metric.label}</span>
                    <strong>{metric.value}</strong>
                  </div>
                ))}
              </div>

              <div className="electra-panel-heading electra-subheading">
                <div>
                  <h3>Monthly Average Demand</h3>
                  <p>Average historical load from January to December</p>
                </div>
              </div>

              <div className="electra-chart-area electra-chart-compact electra-pattern-chart">
                {Array.isArray(seasonalData.monthly_profile) &&
                seasonalData.monthly_profile.length > 0 ? (
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={seasonalData.monthly_profile}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#263449" />
                      <XAxis
                        dataKey="month_name"
                        tick={{ fill: "#94a3b8", fontSize: 10 }}
                        interval={0}
                        angle={-25}
                        textAnchor="end"
                        height={55}
                      />
                      <YAxis tick={{ fill: "#94a3b8", fontSize: 10 }} width={45} />
                      <Tooltip
                        formatter={(value) => [formatNumber(value), "Average load"]}
                        contentStyle={{
                          background: "#111c2e",
                          border: "1px solid #334155",
                          borderRadius: 8,
                          color: "#e2e8f0",
                        }}
                      />
                      <Bar
                        dataKey="average_load"
                        name="Average load"
                        fill="#38bdf8"
                        radius={[4, 4, 0, 0]}
                      />
                    </BarChart>
                  </ResponsiveContainer>
                ) : (
                  <EmptyChart message="No monthly seasonal observations were returned by the API." />
                )}
              </div>

              <div className="electra-panel-heading electra-subheading">
                <div>
                  <h3>Seasonal Average Demand</h3>
                  <p>Comparison across four meteorological seasons</p>
                </div>
              </div>

              <div className="electra-chart-area electra-chart-compact electra-pattern-chart">
                {Array.isArray(seasonalData.seasonal_profile) &&
                seasonalData.seasonal_profile.length > 0 ? (
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={seasonalData.seasonal_profile}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#263449" />
                      <XAxis dataKey="season" tick={{ fill: "#94a3b8", fontSize: 11 }} />
                      <YAxis tick={{ fill: "#94a3b8", fontSize: 10 }} width={45} />
                      <Tooltip
                        formatter={(value) => [formatNumber(value), "Average load"]}
                        contentStyle={{
                          background: "#111c2e",
                          border: "1px solid #334155",
                          borderRadius: 8,
                          color: "#e2e8f0",
                        }}
                      />
                      <Bar
                        dataKey="average_load"
                        name="Average load"
                        fill="#a78bfa"
                        radius={[4, 4, 0, 0]}
                      />
                    </BarChart>
                  </ResponsiveContainer>
                ) : (
                  <EmptyChart message="No seasonal comparison observations were returned by the API." />
                )}
              </div>

              {seasonalData.note && (
                <div className="electra-result-footnote">
                  <Info size={15} />
                  <span>{seasonalData.note}</span>
                </div>
              )}
            </>
          )}
        </section>
      </div>

      <section className="electra-panel">
        <div className="electra-panel-heading">
          <div>
            <h3>Weather vs Electricity Demand</h3>
            <p>Explore the statistical relationship between weather and electricity load</p>
          </div>
          <span className="electra-chart-tag">WEATHER RELATIONSHIP</span>
        </div>

        {weatherAnalysisLoading ? (
          <div className="electra-chart-area electra-chart-compact">
            <EmptyChart message="Loading weather-load correlation analysis..." />
          </div>
        ) : weatherAnalysisError ? (
          <div className="electra-result-footnote">
            <AlertCircle size={15} />
            <span>{weatherAnalysisError}</span>
          </div>
        ) : weatherAnalysisData ? (
          <>
            {/* Strongest correlation summaries */}
            <div className="electra-weather-relations">
              {weatherAnalysisData.strongest_positive && (
                <div className="electra-relation-card">
                  <TrendingUp size={21} />
                  <div>
                    <strong>Strongest Positive Correlation</strong>
                    <span>
                      {weatherAnalysisData.strongest_positive.feature} · Pearson:{" "}
                      {Number(weatherAnalysisData.strongest_positive.pearson).toFixed(3)}
                    </span>
                  </div>
                </div>
              )}

              {weatherAnalysisData.strongest_negative && (
                <div className="electra-relation-card">
                  <TrendingUp size={21} />
                  <div>
                    <strong>Strongest Negative Correlation</strong>
                    <span>
                      {weatherAnalysisData.strongest_negative.feature} · Pearson:{" "}
                      {Number(weatherAnalysisData.strongest_negative.pearson).toFixed(3)}
                    </span>
                  </div>
                </div>
              )}
            </div>

            {/* Correlation ranking */}
            <div className="electra-panel-heading">
              <div>
                <h4>Weather Feature Correlation Ranking</h4>
                <p>Pearson correlation of each weather feature with electricity load</p>
              </div>
            </div>

            <div style={{ width: "100%", height: 360, minHeight: 360 }}>
                <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={[...(weatherAnalysisData.correlations || [])].sort(
                    (a, b) => Math.abs(Number(b.pearson)) - Math.abs(Number(a.pearson))
                  )}
                  margin={{ top: 20, right: 20, left: 10, bottom: 40 }}
                >
                  <CartesianGrid strokeDasharray="3 3" />
                  <XAxis
                    dataKey="feature"
                    angle={-35}
                    textAnchor="end"
                    interval={0}
                  />
                  <YAxis domain={[-1, 1]} />
                  <Tooltip
                    formatter={(value) => [
                      Number(value).toFixed(4),
                      "Pearson Correlation",
                    ]}
                    labelFormatter={(label) => `Weather Feature: ${label}`}
                    contentStyle={{
                      background: "#111c2e",
                      border: "1px solid #334155",
                      borderRadius: "8px",
                      color: "#e2e8f0",
                    }}
                  />
                  <Legend />
                  <Bar dataKey="pearson" name="Pearson Correlation" fill="#38bdf8" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>

            {/* Scatter plot */}
            {weatherAnalysisData.scatter_data?.length > 0 &&
              weatherAnalysisData.scatter_features?.length > 0 && (
                <>
                  <div className="electra-panel-heading">
                    <div>
                      <h4>Weather Variables vs Electricity Load</h4>
                      <p>Explore the sampled observations for selected weather features</p>
                    </div>
                  </div>

                  {weatherAnalysisData.scatter_features.map((feature) => (
                    <div key={feature} style={{ marginBottom: "24px" }}>
                      <h4 style={{ marginBottom: "12px" }}>{feature} vs LOAD</h4>

                      <div style={{ width: "100%", height: 320, minHeight: 320 }}>
                        <ResponsiveContainer width="100%" height="100%">
                          <ScatterChart
                            margin={{ top: 20, right: 20, bottom: 20, left: 10 }}
                          >
                            <CartesianGrid strokeDasharray="3 3" />

                            <XAxis
                              type="number"
                              dataKey="load"
                              name="Electricity Load"
                              label={{
                                value: "Electricity Load",
                                position: "insideBottom",
                                offset: -10,
                              }}
                            />

                            <YAxis
                              type="number"
                              dataKey={feature}
                              name={feature}
                            />

                            <ZAxis range={[40, 40]} />

                            <Tooltip
                              cursor={{ strokeDasharray: "3 3" }}
                              formatter={(value, name) => [
                                Number(value).toFixed(2),
                                name,
                              ]}
                              contentStyle={{
                                background: "#111c2e",
                                border: "1px solid #334155",
                                borderRadius: "8px",
                                color: "#e2e8f0",
                              }}
                            />

                            <Scatter
                              data={weatherAnalysisData.scatter_data}
                              name={feature}
                              fill="#38bdf8"
                              fillOpacity={0.75}
                            />
                          </ScatterChart>
                        </ResponsiveContainer>
                      </div>
                    </div>
                  ))}
                </>
              )}

            {/* Explanation */}
            {weatherAnalysisData.note && (
              <div className="electra-result-footnote">
                <Info size={15} />
                <span>{weatherAnalysisData.note}</span>
              </div>
            )}
          </>
        ) : (
          <div className="electra-chart-area electra-chart-compact">
            <EmptyChart message="Weather analysis data is unavailable." />
          </div>
        )}
      </section>

      <div className="electra-page-footnote">
        <Info size={14} />
        <span>
          The historical forecast panel uses the trained E1_S42 model.
          Historical consumption, daily and weekly patterns, and seasonal
          distribution are loaded from the GEFCom2014 analytics endpoints.
          Weather-load correlation analysis is loaded from the weather analytics endpoint.
        </span>
      </div>
    </div>
  );
}

export default HistoricalAnalysis;