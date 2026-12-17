"""Separate local FastAPI application; the legacy API remains untouched."""
from __future__ import annotations
from contextlib import asynccontextmanager
import os
from pathlib import Path
from typing import Annotated, Literal
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field
from .service import load_service, StorageError
from .store import EventStore

STATIC=Path(__file__).with_name("static")
Asset=Annotated[str,Field(min_length=1,max_length=80,pattern=r"^[A-Za-z0-9_.-]+$")]
Cycle=Annotated[int,Field(strict=True,ge=1,le=1_000_000_000)]
FiniteFloat=Annotated[float,Field(strict=True,allow_inf_nan=False)]
SampleArray=Annotated[list[FiniteFloat],Field(min_length=1,max_length=3000)]

class InputModel(BaseModel):
    model_config=ConfigDict(extra="forbid")

class EngineInput(InputModel):
    asset_id:Asset
    cycle:Cycle
    observed_at:FiniteFloat|None=None
    settings:dict[str,FiniteFloat]=Field(max_length=3)
    sensors:dict[str,FiniteFloat]=Field(max_length=21)

class BatteryInput(InputModel):
    asset_id:Asset
    cycle:Cycle
    observed_at:FiniteFloat|None=None
    time_seconds:SampleArray
    voltage:SampleArray
    current:SampleArray

class Question(InputModel):
    question:str=Field(min_length=1,max_length=1200)
    event_id:str|None=Field(default=None,max_length=36)
    online:bool=False

def create_app(store=None,service=None):
    @asynccontextmanager
    async def lifespan(app):
        actual=store or EventStore.from_env()
        actual.initialize()  # Explicit PostgreSQL failure never falls back silently.
        app.state.service=service or load_service(actual)
        try:yield
        finally:app.state.service.close()

    app=FastAPI(title="SentinelX Monitoring",version="2.0",lifespan=lifespan)
    app.mount("/static",StaticFiles(directory=STATIC),name="static")

    def svc(request):
        return request.app.state.service

    @app.get("/",include_in_schema=False)
    def page():
        return FileResponse(STATIC/"index.html")

    @app.get("/api/health")
    def health(request:Request):
        s=svc(request)
        try:db=s.store.ping()
        except Exception:raise HTTPException(503,"Event store unavailable")
        return {"database":s.store.backend,"database_ready":db,
                "engine_rul_ready":s.engine is not None,"battery_soh_ready":s.battery is not None,
                "engine_anomaly_ready":bool(s.engine is not None and getattr(s.engine.anomaly_scorer,"available",False)),
                "run_id":s.run_id,"online_enabled":os.getenv("SENTINELX_ALLOW_ONLINE")=="1",
                "state_scope":"single_process; resets on restart"}

    @app.post("/api/telemetry/engine")
    def engine(body:EngineInput,request:Request):
        try:return svc(request).ingest_engine(body.model_dump())
        except StorageError as e:raise HTTPException(503,str(e))

    @app.post("/api/telemetry/battery")
    def battery(body:BatteryInput,request:Request):
        try:return svc(request).ingest_battery(body.model_dump())
        except StorageError as e:raise HTTPException(503,str(e))

    @app.get("/api/history")
    def history(request:Request,domain:Literal["engine","battery"]|None=None,
                asset:Asset|None=None,limit:int=Query(100,ge=1,le=500),
                current_run:bool=False):
        s=svc(request)
        try:return s.store.history(domain,asset,limit,s.run_id if current_run else None)
        except Exception:raise HTTPException(503,"Event store unavailable")

    @app.post("/api/demo/{domain}")
    def demo(domain:Literal["engine","battery"],request:Request,count:int=Query(12,ge=1,le=32)):
        s=svc(request)
        try:return s.replay_engine(count) if domain=="engine" else s.replay_battery(count)
        except StorageError as e:raise HTTPException(503,str(e))
        except FileNotFoundError as e:raise HTTPException(404,str(e))
        except ValueError as e:raise HTTPException(422,str(e))

    @app.post("/api/assistant")
    def ask(body:Question,request:Request):
        if body.online and os.getenv("SENTINELX_ALLOW_ONLINE")!="1":
            raise HTTPException(403,"Online mode is not enabled on the server")
        try:return svc(request).ask(body.question,body.event_id,body.online)
        except KeyError:raise HTTPException(404,"Event not found")
        except ValueError as e:raise HTTPException(422,str(e))

    return app

app=create_app()
