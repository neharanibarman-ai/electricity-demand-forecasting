import { Routes, Route, useLocation, Navigate } from "react-router-dom";
import {
  Activity,
  CalendarClock,
  FlaskConical,
} from "lucide-react";

import Sidebar from "../components/Sidebar";
import Dashboard from "../pages/Dashboard";
import HistoricalAnalysis from "../pages/HistoricalAnalysis";
import ModelPerformancePage from "../pages/ModelPerformancePage";
import WeatherDashboard from "../pages/WeatherDashboard";

const pageDetails = {
  "/": {
  },
  
};

function MainLayout() {
  const location = useLocation();
  const currentPage = pageDetails[location.pathname] || pageDetails["/"];

  return (
    <div className="application">
      <Sidebar />

      <div className="main-area">
        <header className="top-header">
          <div className="header-left">
            <h1>{currentPage.title}</h1>
            <p>{currentPage.description}</p>
          </div>

          <div className="header-right">
            <div className="header-meta">
              <Activity size={16} />
              <span>Research & Development</span>
            </div>

            <div className="header-divider" />

            <div className="header-meta">
              <CalendarClock size={16} />
              <span>168h → 24h</span>
            </div>
          </div>
        </header>

        <main className="page-content">
          <Routes>
            <Route path="/" element={<Dashboard />} />
            <Route path="/history" element={<HistoricalAnalysis />} />
            <Route path="/performance" element={<ModelPerformancePage />} />
            <Route path="/weather" element={<WeatherDashboard />} />

            {/* Keep old URLs working */}
            <Route path="/forecast" element={<Navigate to="/history" replace />} />
            <Route path="/about" element={<Navigate to="/weather" replace />} />
            <Route path="*" element={<Navigate to="/" replace />} />
          </Routes>
        </main>
      </div>
    </div>
  );
}

export default MainLayout;