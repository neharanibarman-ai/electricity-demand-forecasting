import { useEffect, useState } from "react";
import {
  LayoutDashboard,
  History,
  BarChart3,
  CloudSun,
  Zap,
} from "lucide-react";
import { NavLink } from "react-router-dom";

const API_URL =
  import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000";

const navigationItems = [
  {
    label: "Main Dashboard",
    path: "/",
    icon: LayoutDashboard,
    end: true,
  },
  {
    label: "Historical Analysis",
    path: "/history",
    icon: History,
  },
  {
    label: "Model Performance",
    path: "/performance",
    icon: BarChart3,
  },
  {
    label: "Weather Dashboard",
    path: "/weather",
    icon: CloudSun,
  },
];

function Sidebar() {
  const [apiStatus, setApiStatus] = useState("checking");

  useEffect(() => {
    let isMounted = true;

    const checkAPI = async () => {
      try {
        const response = await fetch(`${API_URL}/api/health`);

        if (!response.ok) {
          throw new Error("API unavailable");
        }

        if (isMounted) {
          setApiStatus("connected");
        }
      } catch {
        if (isMounted) {
          setApiStatus("disconnected");
        }
      }
    };

    checkAPI();

    const interval = setInterval(checkAPI, 15000);

    return () => {
      isMounted = false;
      clearInterval(interval);
    };
  }, []);

  const statusText = {
    checking: "Checking API...",
    connected: "API Connected",
    disconnected: "API Disconnected",
  };

  return (
    <aside className="sidebar">
      <div className="sidebar-brand">
        <div className="sidebar-logo">
          <Zap size={25} />
        </div>

        <div>
          <div className="sidebar-title">ELECTRA</div>
          <div className="sidebar-subtitle">
            ELECTRICITY
            <br />
            INTELLIGENCE
          </div>
        </div>
      </div>

      <div className="nav-section-title">WORKSPACE</div>

      <nav className="sidebar-nav">
        {navigationItems.map((item) => {
          const Icon = item.icon;

          return (
            <NavLink
              key={item.path}
              to={item.path}
              end={item.end}
              className={({ isActive }) =>
                `sidebar-link ${isActive ? "active" : ""}`
              }
            >
              <Icon size={20} />
              <span>{item.label}</span>
            </NavLink>
          );
        })}
      </nav>

      <div className="sidebar-bottom">
        <div className="connection-box">
          <div className={`connection-dot ${apiStatus}`} />

          <div>
            <div className="connection-title">{statusText[apiStatus]}</div>
            <div className="connection-subtitle">
              FastAPI · Port 8000
            </div>
          </div>
        </div>

        <div className="sidebar-version">ELECTRA · v1.0</div>
      </div>
    </aside>
  );
}

export default Sidebar;