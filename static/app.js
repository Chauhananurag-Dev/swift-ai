(() => {
  const raw = document.querySelector("#chart-data");
  if (!raw || typeof Chart === "undefined") return;
  const data = JSON.parse(raw.textContent);
  Chart.defaults.color = "#94a3b8";
  Chart.defaults.font.family = '"DM Sans", sans-serif';
  Chart.defaults.borderColor = "rgba(165, 181, 220, .13)";
  const palette = ["#7779f4", "#12b9cf", "#18c797", "#f7b84d", "#d18cf4", "#fb7185"];

  const bars = (id, rows, label) => {
    const canvas = document.getElementById(id);
    if (!canvas || !rows) return;
    new Chart(canvas, {
      type: "bar",
      data: {
        labels: rows.map((row) => row.label),
        datasets: [{
          label,
          data: rows.map((row) => row.mean),
          backgroundColor: rows.map((_, index) => palette[index % palette.length]),
          borderRadius: 5,
          maxBarThickness: 30
        }]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { display: false } },
        scales: {
          x: { grid: { display: false } },
          y: { beginAtZero: false, grid: { color: "rgba(165,181,220,.1)" } }
        }
      }
    });
  };
  const histogram = (id, labels, counts) => {
    const canvas = document.getElementById(id);
    if (!canvas) return;
    new Chart(canvas, {
      type: "bar",
      data: { labels, datasets: [{ label: "Deliveries", data: counts, backgroundColor: "#15b9cc", borderRadius: 5 }] },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { display: false } },
        scales: { x: { grid: { display: false } }, y: { beginAtZero: true } }
      }
    });
  };
  if (data.groups) {
    bars("traffic-chart", data.groups.traffic_level, "Average minutes");
    bars("weather-chart", data.groups.weather, "Average minutes");
    bars("vehicle-chart", data.groups.vehicle_type, "Average minutes");
    bars("time-chart", data.groups.time_of_day, "Average minutes");
    bars("prep-chart", data.preparation, "Average minutes");
  }
  if (data.distribution) histogram("delivery-chart", data.distribution.labels, data.distribution.counts);
  if (data.models) {
    new Chart(document.getElementById("model-chart"), {
      type: "bar",
      data: {
        labels: data.models.map((row) => row.model),
        datasets: [
          { label: "MAE (min)", data: data.models.map((row) => row.mae), backgroundColor: "#7779f4" },
          { label: "RMSE (min)", data: data.models.map((row) => row.rmse), backgroundColor: "#11b9c9" }
        ]
      },
      options: { responsive: true, maintainAspectRatio: false, scales: { x: { grid: { display: false } }, y: { beginAtZero: true } } }
    });
  }
})();
