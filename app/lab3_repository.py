"""Настройки доставки, исходящие задания и трассы в PostgreSQL."""

import json
from datetime import date, datetime, timedelta
from uuid import UUID, uuid4

from app.lab2_models import Place

SCHEMA = """
CREATE TABLE IF NOT EXISTS lab3_notifications (
    actor_id bigint PRIMARY KEY,
    destination_chat_id bigint NOT NULL,
    city jsonb,
    pending_city jsonb,
    city_nonce uuid,
    city_expires_at timestamptz,
    briefing_enabled boolean NOT NULL DEFAULT false
);
CREATE TABLE IF NOT EXISTS lab3_outbox (
    id uuid PRIMARY KEY,
    actor_id bigint NOT NULL REFERENCES lab3_notifications(actor_id),
    kind text NOT NULL CHECK (kind IN ('reminder_delivery','daily_briefing')),
    event_key text NOT NULL,
    due_at timestamptz NOT NULL,
    deadline timestamptz NOT NULL,
    next_attempt_at timestamptz NOT NULL,
    attempts integer NOT NULL DEFAULT 0 CHECK (attempts BETWEEN 0 AND 3),
    status text NOT NULL DEFAULT 'pending'
        CHECK (status IN ('pending','sending','sent','failed','missed','skipped')),
    lease_until timestamptz,
    lease_id uuid,
    error_code text,
    UNIQUE (kind, event_key)
);
CREATE INDEX IF NOT EXISTS lab3_outbox_due ON lab3_outbox (next_attempt_at)
    WHERE status IN ('pending', 'sending');
CREATE TABLE IF NOT EXISTS lab3_traces (
    trace_id uuid PRIMARY KEY, request_id uuid NOT NULL,
    actor_id bigint NOT NULL, started_at timestamptz NOT NULL
);
CREATE INDEX IF NOT EXISTS lab3_latest_trace ON lab3_traces (actor_id, started_at DESC);
CREATE TABLE IF NOT EXISTS lab3_spans (
    span_id uuid PRIMARY KEY, trace_id uuid NOT NULL REFERENCES lab3_traces ON DELETE CASCADE,
    parent_span_id uuid, started_at timestamptz NOT NULL, finished_at timestamptz NOT NULL,
    component text NOT NULL, operation text NOT NULL, status text NOT NULL,
    tool_name text, model_name text, input_tokens integer, output_tokens integer, error_code text
);
CREATE INDEX IF NOT EXISTS lab3_spans_by_trace ON lab3_spans (trace_id, started_at);
"""

PREFERENCES = """
SELECT n.*, p.timezone FROM lab3_notifications n
LEFT JOIN lab2_profiles p ON p.chat_id = n.actor_id
"""


def preferences(row):
    if row is None:
        return {"city": None, "timezone": None, "briefing_enabled": False}
    values = dict(row)
    values["city"] = Place.model_validate_json(row["city"]) if row["city"] is not None else None
    return values


class Lab3Repository:
    def __init__(self, pool):
        self.pool = pool

    async def initialize(self):
        await self.pool.execute(SCHEMA)

    async def remember_private_chat(self, actor_id, destination_chat_id):
        await self.pool.execute(
            "INSERT INTO lab3_notifications(actor_id, destination_chat_id) VALUES ($1,$2) "
            "ON CONFLICT(actor_id) DO UPDATE SET destination_chat_id=EXCLUDED.destination_chat_id "
            "WHERE lab3_notifications.destination_chat_id <> EXCLUDED.destination_chat_id",
            actor_id,
            destination_chat_id,
        )

    async def preferences(self, actor_id):
        return preferences(await self.pool.fetchrow(PREFERENCES + " WHERE n.actor_id=$1", actor_id))

    async def propose_city(self, actor_id, city, now):
        nonce = uuid4()
        await self.pool.execute(
            "UPDATE lab3_notifications SET pending_city=$2, city_nonce=$3, city_expires_at=$4 "
            "WHERE actor_id=$1",
            actor_id,
            json.dumps(city.model_dump(include={"name", "country", "admin1"})),
            nonce,
            now + timedelta(minutes=5),
        )
        return nonce

    async def pending_city(self, actor_id, nonce, now):
        value = await self.pool.fetchval(
            "SELECT pending_city FROM lab3_notifications "
            "WHERE actor_id=$1 AND city_nonce=$2 AND city_expires_at>$3",
            actor_id,
            nonce,
            now,
        )
        return json.loads(value) if value else None

    async def confirm_city(self, actor_id, nonce, now, city=None):
        row = await self.pool.fetchrow(
            "UPDATE lab3_notifications SET city=COALESCE($4::jsonb,city), "
            "pending_city=NULL,city_nonce=NULL,city_expires_at=NULL "
            "WHERE actor_id=$1 AND city_nonce=$2 AND city_expires_at>$3 RETURNING city",
            actor_id,
            nonce,
            now,
            city.model_dump_json() if city else None,
        )
        return row is not None

    async def set_briefing(self, actor_id, enabled):
        return await self.pool.fetchval(
            "UPDATE lab3_notifications n SET briefing_enabled=$2 WHERE actor_id=$1 AND "
            "(NOT $2 OR (city IS NOT NULL AND EXISTS (SELECT 1 FROM lab2_profiles p "
            "WHERE p.chat_id=n.actor_id AND p.timezone IS NOT NULL))) RETURNING true",
            actor_id,
            enabled,
        )

    async def briefing_profiles(self):
        rows = await self.pool.fetch(
            PREFERENCES
            + " WHERE n.briefing_enabled AND n.city IS NOT NULL AND p.timezone IS NOT NULL"
        )
        return [preferences(row) for row in rows]

    async def queue_reminders(self, now):
        # UUID совпадает с ID подтверждённого напоминания, поэтому повторная подготовка безопасна.
        await self.pool.execute(
            """
            INSERT INTO lab3_outbox
                (id, actor_id, kind, event_key, due_at, deadline, next_attempt_at)
            SELECT r.id,r.chat_id,'reminder_delivery',r.id::text,r.remind_at,
                   r.remind_at + interval '15 minutes',r.remind_at
            FROM lab2_reminders r JOIN lab2_actions a ON a.id=r.action_id
            JOIN lab3_notifications n ON n.actor_id=r.chat_id
            WHERE a.status='completed' AND r.remind_at <= $1
              AND NOT EXISTS (SELECT 1 FROM lab3_outbox WHERE id=r.id)
            ON CONFLICT(kind,event_key) DO NOTHING
            """,
            now,
        )

    async def queue_briefing(self, actor_id, local_date: date, due_at: datetime):
        await self.pool.execute(
            """
            INSERT INTO lab3_outbox
                (id, actor_id, kind, event_key, due_at, deadline, next_attempt_at)
            VALUES($1,$2,'daily_briefing',$3,$4::timestamptz,$4 + interval '1 hour',$4)
            ON CONFLICT(kind,event_key) DO NOTHING
            """,
            uuid4(),
            actor_id,
            f"{actor_id}:{local_date.isoformat()}",
            due_at,
        )

    async def claim(self, now, limit=8):
        async with self.pool.acquire() as conn, conn.transaction():
            await conn.execute(
                """
                UPDATE lab3_outbox SET
                    status=CASE WHEN attempts>=3 THEN 'failed' ELSE 'missed' END,
                    error_code=CASE WHEN attempts>=3 THEN 'attempts_exhausted' ELSE 'expired' END,
                    lease_id=NULL,lease_until=NULL
                WHERE ((status='pending') OR (status='sending' AND lease_until <= $1))
                    AND (deadline < $1 OR attempts>=3)
                """,
                now,
            )
            return await conn.fetch(
                """
                WITH selected AS (
                    SELECT id FROM lab3_outbox
                    WHERE next_attempt_at <= $1 AND deadline >= $1 AND attempts < 3
                        AND (status='pending' OR (status='sending' AND lease_until <= $1))
                    ORDER BY next_attempt_at,id LIMIT $2 FOR UPDATE SKIP LOCKED
                )
                UPDATE lab3_outbox o SET status='sending', attempts=attempts+1,
                    lease_id=$3, lease_until=$1 + interval '2 minutes'
                FROM selected WHERE o.id=selected.id RETURNING o.*
                """,
                now,
                limit,
                uuid4(),
            )

    async def owns_lease(self, job, now):
        return await self.pool.fetchval(
            "SELECT true FROM lab3_outbox WHERE id=$1 AND lease_id=$2 AND lease_until>$3 "
            "AND status='sending'",
            job["id"],
            job["lease_id"],
            now,
        )

    async def finish(self, job, status, error=None, next_attempt=None):
        await self.pool.execute(
            """
            UPDATE lab3_outbox SET status=$3,error_code=$4,lease_id=NULL,lease_until=NULL,
                next_attempt_at=COALESCE($5,next_attempt_at)
            WHERE id=$1 AND lease_id=$2 AND status='sending'
            """,
            job["id"],
            job["lease_id"],
            status,
            error,
            next_attempt,
        )

    async def reminder(self, event_id, actor_id):
        return await self.pool.fetchrow(
            "SELECT r.* FROM lab2_reminders r JOIN lab2_actions a ON a.id=r.action_id "
            "WHERE r.id=$1 AND r.chat_id=$2 AND a.status='completed'",
            event_id,
            actor_id,
        )

    async def day_reminders(self, actor_id, start, end):
        return await self.pool.fetch(
            "SELECT r.text, r.remind_at FROM lab2_reminders r "
            "JOIN lab2_actions a ON a.id=r.action_id "
            "WHERE r.chat_id=$1 AND r.remind_at >= $2 AND r.remind_at < $3 "
            "AND a.status='completed' "
            "ORDER BY r.remind_at, r.id LIMIT 11",
            actor_id,
            start,
            end,
        )

    async def save_trace(self, actor_id, trace):
        if not trace.spans:
            return
        async with self.pool.acquire() as conn, conn.transaction():
            await conn.execute(
                "INSERT INTO lab3_traces VALUES($1,$2,$3,$4)",
                trace.trace_id,
                trace.request_id,
                actor_id,
                trace.spans[0]["started_at"],
            )
            await conn.executemany(
                """
                INSERT INTO lab3_spans
                    (trace_id,span_id,parent_span_id,started_at,finished_at,component,operation,status,
                     tool_name,model_name,input_tokens,output_tokens,error_code)
                VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13)
                """,
                [(trace.trace_id, *stage.values()) for stage in trace.spans],
            )

    async def trace(self, actor_id, identity: UUID | None):
        return await self.pool.fetch(
            """
            SELECT s.* FROM lab3_spans s WHERE s.trace_id = (
                SELECT trace_id FROM lab3_traces
                WHERE actor_id=$1 AND ($2::uuid IS NULL OR trace_id=$2)
                ORDER BY started_at DESC LIMIT 1
            ) ORDER BY s.started_at, s.span_id
            """,
            actor_id,
            identity,
        )
