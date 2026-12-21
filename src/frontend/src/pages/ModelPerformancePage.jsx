import {
  Brain,
  Layers,
  Database,
  Cloud,
  CloudSun,
  Activity,
  Clock,
  BarChart3,
  AlertCircle,
  Target
} from "lucide-react";

function ModelPerformancePage() {

  const experiments = [
    {
      id: "E0",
      title: "Load + Temporal Features",
      description:
        "Uses historical electricity demand and engineered calendar features without weather information.",
      features: "22 historical features",
      icon: Database,
      status: "Research baseline"
    },
    {
      id: "E1",
      title: "Load + Historical Weather",
      description:
        "Incorporates historical weather observations alongside electricity demand and temporal features.",
      features: "47 historical features",
      icon: Cloud,
      status: "Realistic weather setting"
    },
    {
      id: "E2",
      title: "Perfect Future Weather",
      description:
        "Uses actual future weather observations as an oracle benchmark to estimate the benefit of perfect weather information.",
      features: "47 historical + 38 future features",
      icon: CloudSun,
      status: "Oracle benchmark"
    },
    {
      id: "E3",
      title: "Uncertain Future Weather",
      description:
        "Evaluates forecasting performance under different levels of synthetic future-weather uncertainty.",
      features: "U0, U0.5, U1, U2 and U3",
      icon: Activity,
      status: "Uncertainty analysis"
    }
  ];

  const evaluationMetrics = [
    {
      name: "MAE",
      description:
        "Mean Absolute Error — average absolute prediction error.",
      objective: "Lower is better"
    },
    {
      name: "RMSE",
      description:
        "Root Mean Squared Error — penalizes larger prediction errors.",
      objective: "Lower is better"
    },
    {
      name: "MAPE",
      description:
        "Mean Absolute Percentage Error — measures relative prediction error.",
      objective: "Lower is better"
    },
    {
      name: "sMAPE",
      description:
        "Symmetric Mean Absolute Percentage Error — measures symmetric relative error.",
      objective: "Lower is better"
    },
    {
      name: "R²",
      description:
        "Coefficient of Determination — measures explained variance.",
      objective: "Higher is better"
    }
  ];

  return (
    <div className="page">

      {/* PAGE HEADER */}

      <div className="page-heading">

        <div className="eyebrow">
          <Brain size={16} />
          RESEARCH MODEL EVALUATION
        </div>

        <h2>
          Model Performance
        </h2>

        <p>
          Comparative evaluation of deep-learning
          electricity demand forecasting experiments,
          weather feature configurations and
          uncertainty conditions.
        </p>

      </div>


      {/* RESEARCH STATUS */}

      <section className="forecast-period-panel">

        <div className="forecast-period-icon">
          <AlertCircle size={21} />
        </div>

        <div className="forecast-period-content">

          <div className="forecast-period-label">
            MODEL SELECTION STATUS
          </div>

          <div className="forecast-period-title">
            Final Evaluation in Progress
          </div>

          <div className="forecast-period-description">
            Matched-seed experiments and final
            comparative analysis are being completed
            before selecting the deployment model.
          </div>

        </div>

        <div
          className="forecast-status"
          style={{ color: "#f59e0b" }}
        >
          <AlertCircle size={17} />
          Pending
        </div>

      </section>


      {/* EXPERIMENT CONFIGURATIONS */}

      <section className="panel">

        <div className="panel-header">

          <div>
            <div className="panel-title">
              Research Experiment Configurations
            </div>

            <div className="panel-subtitle">
              Four experimental settings used to
              investigate weather-informed forecasting.
            </div>
          </div>

          <div className="model-badge">
            <Layers size={15} />
            E0–E3
          </div>

        </div>


        <div className="experiment-grid">

          {experiments.map((experiment) => {

            const Icon = experiment.icon;

            return (
              <div
                className="architecture-card"
                key={experiment.id}
              >

                <div className="architecture-heading">

                  <Icon size={21} />

                  <div>
                    <h3>
                      {experiment.id}: {experiment.title}
                    </h3>

                    <span>
                      {experiment.status}
                    </span>
                  </div>

                </div>

                <p>
                  {experiment.description}
                </p>

                <div className="selection-stat">

                  <span>
                    Configuration
                  </span>

                  <strong>
                    {experiment.features}
                  </strong>

                </div>

              </div>
            );

          })}

        </div>

      </section>


      {/* FORECASTING CONFIGURATION */}

      <section className="performance-grid">

        <div className="architecture-card">

          <div className="architecture-heading">

            <Clock size={21} />

            <div>
              <h3>
                Forecasting Configuration
              </h3>

              <span>
                Common experimental setup
              </span>
            </div>

          </div>


          <div className="architecture-flow">

            <div>
              Historical Input
              <strong>
                168 Hours
              </strong>
            </div>

            <div className="flow-arrow">
              ↓
            </div>

            <div>
              Deep Learning Model
              <strong>
                LSTM Encoder–Decoder
              </strong>
            </div>

            <div className="flow-arrow">
              ↓
            </div>

            <div>
              Multi-Horizon Prediction
              <strong>
                24 Hours
              </strong>
            </div>

          </div>

          <p>
            The same chronological train, validation
            and test partitioning is used for the
            research experiment comparisons.
          </p>

        </div>


        <div className="selection-card">

          <Target size={25} />

          <h3>
            Final Model Selection
          </h3>

          <p>
            The deployment model will be selected
            after completing the matched-seed
            evaluation and reviewing forecasting
            performance across all 24 horizons.
          </p>

          <div className="selection-stat">
            <span>
              Random Seeds
            </span>

            <strong>
              42, 123, 2025
            </strong>
          </div>

          <div className="selection-stat">
            <span>
              Evaluation Samples
            </span>

            <strong>
              9,042 origins
            </strong>
          </div>

          <div className="selection-stat">
            <span>
              Forecast Horizon
            </span>

            <strong>
              24 Hours
            </strong>
          </div>

        </div>

      </section>


      {/* EVALUATION METRICS */}

      <section className="panel">

        <div className="panel-header">

          <div>
            <div className="panel-title">
              Evaluation Metrics
            </div>

            <div className="panel-subtitle">
              Metrics used to assess forecasting
              accuracy and prediction quality.
            </div>
          </div>

          <div className="model-badge">
            <BarChart3 size={15} />
            Evaluation
          </div>

        </div>


        <div className="metrics-grid">

          {evaluationMetrics.map((metric) => (

            <div
              className="info-card"
              key={metric.name}
            >

              <div className="info-title">
                {metric.name}
              </div>

              <div className="info-description">
                {metric.description}
              </div>

              <div className="info-value">
                {metric.objective}
              </div>

            </div>

          ))}

        </div>

      </section>


      {/* FOOTER */}

      <footer className="footer">

        <span>
          Research Model Evaluation
        </span>

        <span>
          E0 • E1 • E2 • E3
        </span>

      </footer>

    </div>
  );
}

export default ModelPerformancePage;