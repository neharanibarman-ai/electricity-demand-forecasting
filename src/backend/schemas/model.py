from pydantic import BaseModel


class ModelInfoResponse(BaseModel):
    configured: bool
    model_name: str | None = None
    model_version: str | None = None
    status: str
    message: str
