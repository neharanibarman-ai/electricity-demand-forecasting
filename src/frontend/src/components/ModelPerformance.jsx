import {
  Database,
  Cloud,
  CloudSun,
  Activity,
  Clock,
  AlertCircle
} from "lucide-react";

function ModelPerformance() {

  const experiments = [
    {
      model: "E0",
      description: "Load + Temporal Features",
      configuration: "22 historical features",
      icon: Database,
      status: "Baseline"
    },
    {
      model: "E1",
      description: "Load + Historical Weather",
      configuration: "47 historical features",
      icon: Cloud,
      status: "Realistic Setting"
    },
    {
      model: "E2",
      description: "Perfect Future Weather",
      configuration: "47 historical + 38 future features",
      icon: CloudSun,
      status: "Oracle Benchmark"
    },
    {
      model: "E3",
      description: "Uncertain Future Weather",
      configuration: "U0, U0.5, U1, U2, U3",
      icon: Activity,
      status: "Uncertainty Analysis"
    }
  ];

  return (
    <div className="performance-table-wrapper">

      <div className="panel-subtitle" style={{ marginBottom: "20px" }}>
        Research experiments currently undergoing
        final comparative evaluation.
      </div>

      <table className="performance-table">

        <thead>
          <tr>
            <th>Experiment</th>
            <th>Description</th>
            <th>Configuration</th>
            <th>Status</th>
          </tr>
        </thead>

        <tbody>

          {experiments.map((experiment) => {

            const Icon = experiment.icon;

            return (
              <tr key={experiment.model}>

                <td>
                  <div className="model-name">
                    <Icon size={17} />
                    <strong>{experiment.model}</strong>
                  </div>
                </td>

                <td>
                  {experiment.description}
                </td>

                <td>
                  {experiment.configuration}
                </td>

                <td>
                  <span className="selected-badge">
                    {experiment.status}
                  </span>
                </td>

              </tr>
            );
          })}

        </tbody>

      </table>

      <div
        style={{
          display: "flex",
          alignItems: "center",
          gap: "10px",
          marginTop: "20px",
          padding: "14px",
          borderRadius: "10px",
          background: "rgba(245, 158, 11, 0.08)",
          color: "#f59e0b"
        }}
      >
        <AlertCircle size={18} />

        <span style={{ fontSize: "13px" }}>
          Final model selection is pending completion
          of the matched-seed experiments.
        </span>
      </div>

      <div
        style={{
          display: "flex",
          gap: "12px",
          flexWrap: "wrap",
          marginTop: "18px"
        }}
      >
        <span className="model-badge">
          <Clock size={14} />
          168-Hour Input
        </span>

        <span className="model-badge">
          <Activity size={14} />
          24-Hour Output
        </span>
      </div>

    </div>
  );
}

export default ModelPerformance;