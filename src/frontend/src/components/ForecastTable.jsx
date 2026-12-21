function ForecastTable({ data }) {

  return (

    <div className="table-wrapper">

      <table className="forecast-table">

        <thead>

          <tr>
            <th>Hour</th>
            <th>Date & Time</th>
            <th>Forecast Demand</th>
          </tr>

        </thead>


        <tbody>

          {data.map((item) => (

            <tr key={item.horizon_hour}>

              <td>

                <span className="hour-badge">
                  {String(
                    item.horizon_hour
                  ).padStart(2, "0")}
                </span>

              </td>

              <td>
                {item.datetime}
              </td>

              <td className="demand-value">
                {item.forecast_load.toFixed(2)}
                <span> MW</span>
              </td>

            </tr>

          ))}

        </tbody>

      </table>

    </div>

  );
}


export default ForecastTable;