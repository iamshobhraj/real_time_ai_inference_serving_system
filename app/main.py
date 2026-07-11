from fastapi import FastAPI, Response
from pydantic import BaseModel

app = FastAPI(title="AI Inference Serving System")

class InferRequest(BaseModel):
    prompt: str

class InferResponse(BaseModel):
    response: str
    cached: bool = False

@app.post("/infer", response_model=InferResponse)
async def infer(request: InferRequest):
    # Stub response for now
    return InferResponse(response=f"echo: {request.prompt}", cached=False)

@app.get("/metrics")
async def metrics():
    # Stub metrics endpoint returning Prometheus format
    return Response(content="# HELP inference_requests_total Total number of inference requests\n# TYPE inference_requests_total counter\ninference_requests_total 0\n", media_type="text/plain")

@app.post("/admin/toggle-failure")
async def toggle_failure(fail: bool):
    # Stub admin failure toggle for testing
    return {"fail": fail}
