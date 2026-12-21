import {
  ResponsiveContainer,
  AreaChart,
  Area,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip
} from "recharts";


function ForecastChart({ data }) {

  const chartData = data.map(item => ({
    hour: `H${item.horizon_hour}`,

    demand: Number(
      item.forecast_load.toFixed(2)
    ),

    datetime: item.datetime
  }));


  return (

    <ResponsiveContainer
      width="100%"
      height={380}
    >

      <AreaChart
        data={chartData}
        margin={{
          top: 10,
          right: 20,
          left: 0,
          bottom: 10
        }}
      >

        <defs>

          <linearGradient
            id="demandGradient"
            x1="0"
            y1="0"
            x2="0"
            y2="1"
          >

            <stop
              offset="0%"
              stopColor="#818cf8"
              stopOpacity={0.30}
            />

            <stop
              offset="100%"
              stopColor="#818cf8"
              stopOpacity={0.02}
            />

          </linearGradient>

        </defs>


        <CartesianGrid
          strokeDasharray="3 3"
          vertical={false}
        />


        <XAxis
          dataKey="hour"
          tick={{
            fontSize: 12
          }}
        />


        <YAxis
          tick={{
            fontSize: 12
          }}
          width={60}
        />


        <Tooltip
          contentStyle={{
            background: "#101827",
            border: "1px solid rgba(129, 140, 248, 0.25)",
            borderRadius: "10px",
            color: "#e7eaf0"
          }}

          labelStyle={{
            color: "#a5b4fc",
            fontWeight: 700,
            marginBottom: "5px"
          }}

          formatter={(value) => [
            `${Number(value).toFixed(2)} MW`,
            "Demand"
          ]}

          labelFormatter={(label, payload) => {

            if (
              payload &&
              payload.length > 0 &&
              payload[0]?.payload?.datetime
            ) {
              return payload[0].payload.datetime;
            }

            return label;
          }}
        />


        <Area
          type="monotone"
          dataKey="demand"
          stroke="#818cf8"
          strokeWidth={3}
          fill="url(#demandGradient)"
          dot={{
            r: 3,
            fill: "#818cf8"
          }}
          activeDot={{
            r: 6,
            fill: "#818cf8"
          }}
        />

      </AreaChart>

    </ResponsiveContainer>

  );
}


export default ForecastChart;