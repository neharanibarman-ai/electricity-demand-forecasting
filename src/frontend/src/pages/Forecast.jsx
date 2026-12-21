import {
  Brain,
  TrendingUp,
  TrendingDown,
  Clock,
  RefreshCw,
  CalendarDays,
  AlertCircle,
  Database,
  Activity
} from "lucide-react";

import MetricCard from "../components/MetricCard";

function Forecast() {
  return (
    <div className="page">

      {/* PAGE HEADER */}

      <div className="page-heading-row">

        <div>
          <div className="eyebrow">
            <Brain size={16} />
            FORECAST ENGINE
          </div>

          <h2>24-Hour Forecast</h2>

          <p>
            Multi-horizon electricity demand prediction
            using 168 hours of historical input data.
          </p>
        </div>

        <button
          className="primary-button"
          disabled
          title="Available after final model integration"
        >
          <RefreshCw size={17} />
          Model Integration Pending
        </button>

      </div>


      {/* FORECAST CONFIGURATION */}

      <section className="metrics-grid">

        <MetricCard
          title="Historical Input"
          value="168"
          unit="Hours"
          subtitle="Previous seven days"
          icon={<Database size={21} />}
          accent="purple"
        />

        <MetricCard
          title="Forecast Horizon"
          value="24"
          unit="Hours"
          subtitle="Hourly predictions"
          icon={<Clock size={21} />}
          accent="blue"
        />

        <MetricCard
          title="Forecast Frequency"
          value="Hourly"
          subtitle="One prediction per hour"
          icon={<Activity size={21} />}
          accent="green"
        />

        <MetricCard
          title="Model Status"
          value="Pending"
          subtitle="Awaiting final selection"
          icon={<Brain size={21} />}
          accent="orange"
        />

      </section>


      {/* FORECAST CHART */}

      <section className="panel">

        <div className="panel-header">

          <div>
            <div className="panel-title">
              Forecast Curve
            </div>

            <div className="panel-subtitle">
              Hourly predicted electricity demand
            </div>
          </div>

          <div className="model-badge">
            <Brain size={15} />
            Model Pending
          </div>

        </div>

        <div className="chart-container large">

          <div className="loading-state">

            <div style={{ marginBottom: "12px" }}>
              <Activity size={34} />
            </div>

            <strong>
              Forecast not available yet
            </strong>

            <p>
              The final forecasting model is currently
              being evaluated. Predictions will appear
              here after model integration.
            </p>

          </div>

        </div>

      </section>


      {/* HOURLY FORECAST TABLE */}

      <section className="panel">

        <div className="panel-header">

          <div>
            <div className="panel-title">
              Hourly Forecast Details
            </div>

            <div className="panel-subtitle">
              Detailed predictions for the next 24 hours
            </div>
          </div>

          <div className="model-badge">
            <Clock size={15} />
            24-Hour Horizon
          </div>

        </div>

        <div className="loading-state">
          <CalendarDays size={30} />

          <strong>
            Forecast table awaiting model integration
          </strong>

          <p>
            Hourly timestamps and predicted demand
            values will be displayed once the
            forecasting service is enabled.
          </p>
        </div>

      </section>


      {/* FORECAST STATUS */}

      <section className="forecast-period-panel">

        <div className="forecast-period-icon">
          <AlertCircle size={21} />
        </div>

        <div className="forecast-period-content">

          <div className="forecast-period-label">
            FORECAST GENERATION STATUS
          </div>

          <div className="forecast-period-title">
            Awaiting Final Model Integration
          </div>

          <div className="forecast-period-description">
            The forecast API will be activated after
            the final research model and its
            preprocessing pipeline are selected.
          </div>

        </div>

        <div
          className="forecast-status"
          style={{ color: "#f59e0b" }}
        >
          <AlertCircle size={17} />
          In Development
        </div>

      </section>


      {/* FOOTER */}

      <footer className="footer">

        <span>
          Electricity Demand Forecasting System
        </span>

        <span>
          168-hour input → 24-hour output
        </span>

      </footer>

    </div>
  );
}

export default Forecast;