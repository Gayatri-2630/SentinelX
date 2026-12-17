"""Persistent diagnostic event history; parameterized SQL for SQLite/PostgreSQL."""
from __future__ import annotations
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sqlite3
from uuid import uuid4

ROOT=Path(__file__).resolve().parents[3]

class EventStore:
    def __init__(self, url=None, sqlite_path=None):
        self.url=url or None
        self.path=Path(sqlite_path or ROOT/"data/sentinelx_history.sqlite3")
        self.backend="postgresql" if self.url else "sqlite"
        if not self.url:
            self.path.parent.mkdir(parents=True,exist_ok=True)
        self.placeholder="%s" if self.url else "?"

    @classmethod
    def from_env(cls):
        return cls(os.getenv("SENTINELX_DATABASE_URL"),os.getenv("SENTINELX_SQLITE_PATH"))

    @contextmanager
    def connect(self):
        if self.url:
            import psycopg
            conn=psycopg.connect(self.url,connect_timeout=5)
        else:
            conn=sqlite3.connect(self.path,timeout=5)
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def initialize(self):
        # JSON text is portable across backends and is parsed only internally.
        with self.connect() as c:
            c.execute("""CREATE TABLE IF NOT EXISTS sentinelx_events (
                event_id VARCHAR(36) PRIMARY KEY,
                run_id VARCHAR(36) NOT NULL,
                domain VARCHAR(16) NOT NULL,
                asset_id VARCHAR(80) NOT NULL,
                cycle BIGINT NOT NULL,
                received_at DOUBLE PRECISION NOT NULL,
                state VARCHAR(16) NOT NULL,
                disposition VARCHAR(80) NOT NULL,
                result_json TEXT NOT NULL,
                telemetry_json TEXT NOT NULL
            )""")
            c.execute("CREATE INDEX IF NOT EXISTS sentinelx_events_recent ON sentinelx_events (domain, received_at)")
            c.execute("CREATE INDEX IF NOT EXISTS sentinelx_events_asset ON sentinelx_events (domain, asset_id, received_at)")

    def ping(self):
        with self.connect() as c:
            return c.execute("SELECT 1").fetchone()[0]==1

    def append(self, event, telemetry):
        event={**event,"event_id":str(uuid4())}
        payload=json.dumps(event,allow_nan=False,separators=(",",":"))
        args=(event["event_id"],event["run_id"],event["domain"],event["asset_id"],
              event["cycle"],event["received_at"],event["state"],event["disposition"],
              payload,json.dumps(telemetry,allow_nan=False,separators=(",",":")))
        placeholders=",".join([self.placeholder]*len(args))
        with self.connect() as c:
            c.execute("INSERT INTO sentinelx_events (event_id,run_id,domain,asset_id,cycle,received_at,state,disposition,result_json,telemetry_json) VALUES ("+placeholders+")",args)
        return event

    def history(self, domain=None, asset=None, limit=100, run_id=None):
        if not 1<=limit<=500:
            raise ValueError("limit out of range")
        conditions=[]; args=[]
        for column,value in (("domain",domain),("asset_id",asset),("run_id",run_id)):
            if value is not None:
                conditions.append(column+"="+self.placeholder)
                args.append(value)
        where=" WHERE "+" AND ".join(conditions) if conditions else ""
        args.append(limit)
        with self.connect() as c:
            rows=c.execute("SELECT result_json FROM sentinelx_events"+where+
                " ORDER BY received_at DESC, event_id DESC LIMIT "+self.placeholder,args).fetchall()
        return [json.loads(r[0]) for r in rows]

    def get(self, event_id):
        with self.connect() as c:
            row=c.execute("SELECT result_json FROM sentinelx_events WHERE event_id="+self.placeholder,(event_id,)).fetchone()
        return json.loads(row[0]) if row else None
