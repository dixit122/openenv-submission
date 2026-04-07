"""FastAPI application exposing the incident triage environment."""

from __future__ import annotations

from openenv.core.env_server.http_server import create_app

from models import IncidentTriageAction, IncidentTriageObservation
from .incident_triage_environment import IncidentTriageEnvironment


app = create_app(
    IncidentTriageEnvironment,
    IncidentTriageAction,
    IncidentTriageObservation,
    env_name="incident_triage_env",
    max_concurrent_envs=4,
)


def main(host: str = "0.0.0.0", port: int = 8000) -> None:
    import uvicorn

    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    main()
