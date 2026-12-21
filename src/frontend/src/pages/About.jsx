import {
  Brain,
  Database,
  Layers,
  Target,
  Zap,
  CloudSun,
  Clock,
  Code2
} from "lucide-react";

function About() {

  const technologies = [
    "Python",
    "TensorFlow",
    "LSTM",
    "GRU",
    "Transformer",
    "FastAPI",
    "React",
    "Recharts",
    "Pandas",
    "NumPy",
    "Scikit-learn",
    "PostgreSQL"
  ];

  return (

    <div className="page">

      {/* PAGE HEADER */}

      <div className="page-heading">

        <div className="eyebrow">
          <Brain size={16} />
          PROJECT INFORMATION
        </div>

        <h2>
          About ELECTRA
        </h2>

        <p>
          A deep-learning-based multi-horizon
          electricity demand forecasting system.
        </p>

      </div>


      {/* PROJECT HERO */}

      <section className="about-hero">

        <div className="about-icon">
          <Zap size={42} />
        </div>

        <div>

          <h2>
            Electricity Demand Forecasting
          </h2>

          <p>
            ELECTRA investigates multi-horizon electricity
            demand forecasting using historical consumption,
            temporal patterns and weather-related information.
            The research evaluates different feature
            configurations and weather uncertainty conditions
            to understand their influence on forecasting
            performance.
          </p>

        </div>

      </section>


      {/* PROJECT OVERVIEW */}

      <section className="about-grid">

        <div className="about-card">

          <Database size={22} />

          <h3>
            Dataset
          </h3>

          <p>
            GEFCom2014 electricity load forecasting
            dataset containing historical electricity
            demand and weather variables.
          </p>

        </div>


        <div className="about-card">

          <Layers size={22} />

          <h3>
            Historical Input
          </h3>

          <p>
            A 168-hour historical window representing
            seven days of electricity demand, temporal
            information and, depending on the experiment,
            weather features.
          </p>

        </div>


        <div className="about-card">

          <CloudSun size={22} />

          <h3>
            Weather Analysis
          </h3>

          <p>
            Evaluates historical weather information,
            perfect future-weather benchmarks and
            synthetic future-weather uncertainty.
          </p>

        </div>


        <div className="about-card">

          <Target size={22} />

          <h3>
            Forecast Output
          </h3>

          <p>
            Generates multi-horizon electricity demand
            predictions covering the next 24 hourly
            time steps.
          </p>

        </div>

      </section>


      {/* RESEARCH EXPERIMENTS */}

      <section className="technology-panel">

        <div className="technology-header">

          <div>

            <h3>
              Research Experiments
            </h3>

            <p>
              Experimental configurations used to
              investigate the contribution of weather
              information to electricity demand forecasting.
            </p>

          </div>

        </div>


        <div className="about-grid">

          <div className="about-card">

            <h3>E0 — Baseline</h3>

            <p>
              Electricity load and temporal features
              without weather information.
            </p>

          </div>


          <div className="about-card">

            <h3>E1 — Historical Weather</h3>

            <p>
              Electricity load, temporal features
              and historical weather observations.
            </p>

          </div>


          <div className="about-card">

            <h3>E2 — Perfect Future Weather</h3>

            <p>
              Uses actual future weather information
              as an oracle benchmark.
            </p>

          </div>


          <div className="about-card">

            <h3>E3 — Weather Uncertainty</h3>

            <p>
              Investigates forecasting sensitivity
              under different future-weather
              uncertainty levels.
            </p>

          </div>

        </div>

      </section>


      {/* FORECAST CONFIGURATION */}

      <section className="technology-panel">

        <div className="technology-header">

          <div>

            <h3>
              Forecasting Configuration
            </h3>

            <p>
              Common temporal configuration used
              across the research experiments.
            </p>

          </div>

        </div>


        <div className="technology-list">

          <span>
            <Clock size={14} />
            168-Hour Historical Input
          </span>

          <span>
            <Target size={14} />
            24-Hour Forecast Horizon
          </span>

          <span>
            <Database size={14} />
            Chronological Data Splitting
          </span>

          <span>
            <Brain size={14} />
            Deep Learning Evaluation
          </span>

        </div>

      </section>


      {/* TECHNOLOGY STACK */}

      <section className="technology-panel">

        <div className="technology-header">

          <div>

            <h3>
              Technology Stack
            </h3>

            <p>
              Technologies used in research,
              model development and application development.
            </p>

          </div>

        </div>


        <div className="technology-list">

          {technologies.map((technology) => (

            <span key={technology}>
              {technology}
            </span>

          ))}

        </div>

      </section>


      {/* PROJECT STATUS */}

      <section className="forecast-period-panel">

        <div className="forecast-period-icon">
          <Code2 size={21} />
        </div>

        <div className="forecast-period-content">

          <div className="forecast-period-label">
            PROJECT STATUS
          </div>

          <div className="forecast-period-title">
            Research and Development in Progress
          </div>

          <div className="forecast-period-description">
            Final experimental evaluation, model selection
            and application integration are ongoing.
          </div>

        </div>

      </section>


      {/* FOOTER */}

      <footer className="footer">

        <span>
          ELECTRA — Electricity Demand Forecasting System
        </span>

        <span>
          Deep Learning • Time-Series Forecasting
        </span>

      </footer>

    </div>

  );
}

export default About;