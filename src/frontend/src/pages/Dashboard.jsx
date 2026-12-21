import {
  Brain,
  Database,
  Clock,
  CalendarDays,
  Activity,
  RefreshCw,
  CheckCircle2,
  AlertCircle,
  BarChart3
} from "lucide-react";

import MetricCard from "../components/MetricCard";
import ForecastChart from "../components/ForecastChart";

function Dashboard() {
  return (
    <div className="page">

      {/* =====================================================
          HERO
      ===================================================== */}

      <section className="dashboard-hero">

        <div className="hero-content">

          <div className="eyebrow">
            <Brain size={16} />
            DEEP LEARNING FORECASTING
          </div>

          <h1>
            Electricity Demand
            <span>
              Forecasting
            </span>
          </h1>

          <p>
            Research-driven electricity demand prediction
            using multi-horizon deep learning models.
          </p>

        </div>

        <button
          className="refresh-button"
          disabled
          title="Forecast generation will be enabled after final model integration"
        >
          <RefreshCw size={17} />
          Forecast Integration Pending
        </button>

      </section>


      {/* =====================================================
          PROJECT CONFIGURATION METRICS
      ===================================================== */}

      <section className="metrics-grid">

        <MetricCard
          title="Historical Input Window"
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
          subtitle="Next 24 hourly predictions"
          icon={<Clock size={21} />}
          accent="blue"
        />

        <MetricCard
          title="Dataset"
          value="GEFCom2014"
          subtitle="Research dataset"
          icon={<BarChart3 size={21} />}
          accent="green"
        />

        <MetricCard
          title="Model Selection"
          value="Pending"
          subtitle="Final experiments in progress"
          icon={<Brain size={21} />}
          accent="orange"
        />

      </section>


      {/* =====================================================
          MAIN FORECAST SECTION
      ===================================================== */}

      <section className="dashboard-main-grid">

        {/* FORECAST CHART */}

        <div className="panel chart-panel">

          <div className="panel-header">

            <div>

              <div className="panel-title">
                24-Hour Demand Forecast
              </div>

              <div className="panel-subtitle">
                Hourly electricity demand predictions
              </div>

            </div>

            <div className="model-badge">
              <Brain size={15} />
              Model Pending
            </div>

          </div>

          <div className="chart-container">

            <div className="loading-state">
              <div style={{ marginBottom: "12px" }}>
                <Activity size={32} />
              </div>

              <strong>
                Forecast not generated yet
              </strong>

              <p>
                The forecasting model will be integrated
                after completion of the final experiments.
              </p>
            </div>

          </div>

        </div>


        {/* RIGHT INFORMATION */}

        <div className="dashboard-information">

          <div className="info-card">

            <div className="info-icon">
              <Brain size={20} />
            </div>

            <div className="info-title">
              Final Model
            </div>

            <div className="info-value">
              Pending
            </div>

            <div className="info-description">
              The final architecture will be selected
              after completing the comparative experiments.
            </div>

          </div>


          <div className="info-card">

            <div className="info-icon">
              <Database size={20} />
            </div>

            <div className="info-title">
              Historical Input
            </div>

            <div className="info-value">
              168 Hours
            </div>

            <div className="info-description">
              Seven days of historical electricity
              demand and associated input features.
            </div>

          </div>


          <div className="info-card">

            <div className="info-icon">
              <Clock size={20} />
            </div>

            <div className="info-title">
              Forecast Horizon
            </div>

            <div className="info-value">
              24 Hours
            </div>

            <div className="info-description">
              Multi-horizon hourly electricity demand
              prediction for the following 24 hours.
            </div>

          </div>

        </div>

      </section>


      {/* =====================================================
          FORECAST STATUS
      ===================================================== */}

      <section className="forecast-period-panel">

        <div className="forecast-period-icon">
          <CalendarDays size={21} />
        </div>

        <div className="forecast-period-content">

          <div className="forecast-period-label">
            FORECAST STATUS
          </div>

          <div className="forecast-period-title">
            Awaiting Final Model Integration
          </div>

          <div className="forecast-period-description">
            Forecast generation will become available
            after model selection and backend integration.
          </div>

        </div>

        <div
          className="forecast-status"
          style={{
            color: "#f59e0b"
          }}
        >
          <AlertCircle size={17} />
          In Development
        </div>

      </section>


      {/* =====================================================
          DATASET INFORMATION
      ===================================================== */}

      <section className="dataset-strip">

        <div>
          <span>
            DATASET
          </span>

          <strong>
            GEFCom2014
          </strong>
        </div>

        <div>
          <span>
            HISTORICAL WINDOW
          </span>

          <strong>
            168 Hours
          </strong>
        </div>

        <div>
          <span>
            FORECAST HORIZON
          </span>

          <strong>
            24 Hours
          </strong>
        </div>

        <div>
          <span>
            RESEARCH STATUS
          </span>

          <strong>
            Experiments Ongoing
          </strong>
        </div>

      </section>


      {/* =====================================================
          FOOTER
      ===================================================== */}

      <footer className="footer">

        <span>
          Electricity Demand Forecasting System
        </span>

        <span>
          Deep Learning • Time-Series Forecasting • FastAPI • React
        </span>

      </footer>

    </div>
  );
}

export default Dashboard;