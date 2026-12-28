from fastapi import FastAPI

from api.routes.chat_router import router as chat_router


app = FastAPI(title="Askly API", version="0.1.0")
app.include_router(chat_router, prefix="/api/v1")


@app.get("/health", tags=["health"])
async def health_check() -> dict[str, str]:
    return {"status": "ok"}