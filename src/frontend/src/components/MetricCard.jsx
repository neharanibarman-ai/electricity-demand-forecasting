function MetricCard({
  title,
  value,
  unit = "",
  subtitle,
  icon,
  accent = "blue"
}) {
  const displayValue =
    typeof value === "number"
      ? value.toFixed(2)
      : value ?? "—";

  return (
    <div className={`metric-card ${accent}`}>

      <div className="metric-top">

        <div className="metric-icon">
          {icon}
        </div>

        <span className="metric-title">
          {title}
        </span>

      </div>

      <div className="metric-value">

        {displayValue}

        {unit && (
          <span>
            {unit}
          </span>
        )}

      </div>

      {subtitle && (
        <div className="metric-subtitle">
          {subtitle}
        </div>
      )}

    </div>
  );
}

export default MetricCard;