-- Hosted models, review queue, investigations and alerts.

alter table aegis.plans
    add column investigations_quota bigint not null default 0 check (investigations_quota >= 0),
    add column trainings_quota bigint not null default 0 check (trainings_quota >= 0),
    add column max_models integer not null default 0 check (max_models >= 0);

update aegis.plans set investigations_quota = 10, trainings_quota = 5, max_models = 2 where id = 'free';
update aegis.plans set investigations_quota = 500, trainings_quota = 50, max_models = 10 where id = 'pro';
update aegis.plans set investigations_quota = 5000, trainings_quota = 500, max_models = 50 where id = 'business';

alter table aegis.usage_counters drop constraint usage_counters_metric_check;
alter table aegis.usage_counters add constraint usage_counters_metric_check
    check (metric in ('claims', 'predictions', 'records', 'investigations', 'trainings'));

alter table aegis.monitors
    add column flagged_since_alert bigint not null default 0,
    add column last_alert_at timestamptz,
    add column drift_status text not null default 'collecting',
    add column drift_checked_at timestamptz;
create index monitors_flagged_idx on aegis.monitors (id) where flagged_since_alert > 0;

create table aegis.models (
    id uuid primary key default gen_random_uuid(),
    workspace_id uuid not null references aegis.workspaces (id) on delete cascade,
    monitor_id uuid unique references aegis.monitors (id) on delete cascade,
    parent_id uuid references aegis.models (id) on delete set null,
    name text not null check (char_length(name) between 1 and 80),
    status text not null default 'queued' check (status in ('queued', 'ready', 'failed')),
    problem text,
    options jsonb not null,
    dataset bytea not null,
    n_reviewed integer not null default 0,
    report jsonb,
    artifact bytea,
    signature bytea,
    created_at timestamptz not null default now(),
    trained_at timestamptz
);
create index models_workspace_id_idx on aegis.models (workspace_id, created_at desc);
create index models_parent_id_idx on aegis.models (parent_id);

-- Flagged items keep their data, so that a person or the agent can judge them.
alter table aegis.checks
    add column item jsonb,
    add column finding jsonb,
    add column resolution text check (resolution in ('problem', 'fine')),
    add column actual text,
    add column resolved_by uuid references auth.users (id) on delete set null,
    add column resolved_at timestamptz;
create index checks_open_idx on aegis.checks (workspace_id, id desc)
    where kind <> 'claim' and resolution is null;
create index checks_resolved_by_idx on aegis.checks (resolved_by) where resolved_by is not null;

create table aegis.alert_channels (
    id uuid primary key default gen_random_uuid(),
    workspace_id uuid not null references aegis.workspaces (id) on delete cascade,
    kind text not null check (kind in ('webhook', 'email')),
    target text not null,
    secret text not null,
    created_at timestamptz not null default now(),
    unique (workspace_id, kind, target)
);

create table aegis.jobs (
    id bigint generated always as identity primary key,
    workspace_id uuid not null references aegis.workspaces (id) on delete cascade,
    kind text not null check (kind in ('train', 'alert')),
    payload jsonb not null,
    attempts smallint not null default 0,
    run_at timestamptz not null default now(),
    created_at timestamptz not null default now()
);
create index jobs_run_at_idx on aegis.jobs (run_at, id);
create index jobs_workspace_id_idx on aegis.jobs (workspace_id);

alter table aegis.models enable row level security;
alter table aegis.alert_channels enable row level security;
alter table aegis.jobs enable row level security;

-- Take the next due job. It becomes due again after the lease, so a job of a
-- crashed worker is not lost.
create function aegis.next_job(p_lease interval default '15 minutes')
returns setof aegis.jobs
language sql
set search_path = ''
as $$
    update aegis.jobs j
    set attempts = j.attempts + 1, run_at = now() + p_lease
    where j.id = (
        select id from aegis.jobs
        where run_at <= now()
        order by run_at, id
        for update skip locked
        limit 1
    )
    returning j.*;
$$;

create or replace function aegis.consume(
    p_workspace_id uuid,
    p_metric text,
    p_amount integer,
    p_service_daily_cap bigint default null
)
returns table (outcome text, used bigint, quota bigint)
language plpgsql
set search_path = ''
as $$
declare
    v_plan aegis.plans;
    v_quota bigint;
    v_requests integer;
    v_used bigint;
    v_total bigint;
    v_minute timestamptz := date_trunc('minute', now());
    v_today date := (now() at time zone 'utc')::date;
    v_period date := date_trunc('month', now() at time zone 'utc')::date;
begin
    if p_amount < 1 then
        raise exception 'p_amount must be positive';
    end if;

    select p.* into strict v_plan
    from aegis.workspaces w
    join aegis.plans p on p.id = w.plan_id
    where w.id = p_workspace_id;

    insert into aegis.rate_windows as r (workspace_id, window_start, requests)
    values (p_workspace_id, v_minute, 1)
    on conflict (workspace_id) do update set
        requests = case when r.window_start = excluded.window_start then r.requests + 1 else 1 end,
        window_start = excluded.window_start
    returning r.requests into v_requests;

    if v_requests > v_plan.requests_per_minute then
        return query select 'rate_limited'::text, v_requests::bigint, v_plan.requests_per_minute::bigint;
        return;
    end if;

    v_quota := case p_metric
        when 'claims' then v_plan.claims_quota
        when 'predictions' then v_plan.predictions_quota
        when 'records' then v_plan.records_quota
        when 'investigations' then v_plan.investigations_quota
        when 'trainings' then v_plan.trainings_quota
    end;

    insert into aegis.usage_counters as u (workspace_id, period, metric)
    values (p_workspace_id, v_period, p_metric)
    on conflict do nothing;

    update aegis.usage_counters u
    set used = u.used + p_amount
    where u.workspace_id = p_workspace_id
      and u.period = v_period
      and u.metric = p_metric
      and u.used + p_amount <= v_quota
    returning u.used into v_used;

    if v_used is null then
        select u.used into v_used
        from aegis.usage_counters u
        where u.workspace_id = p_workspace_id and u.period = v_period and u.metric = p_metric;
        return query select 'quota_exceeded'::text, v_used, v_quota;
        return;
    end if;

    if p_service_daily_cap is not null then
        insert into aegis.service_counters as s (day, metric, used)
        values (v_today, p_metric, p_amount)
        on conflict (day, metric) do update set used = s.used + excluded.used
        returning s.used into v_total;
        if v_total > p_service_daily_cap then
            update aegis.service_counters s set used = s.used - p_amount
            where s.day = v_today and s.metric = p_metric;
            perform aegis.refund(p_workspace_id, p_metric, p_amount);
            return query select 'service_busy'::text, v_total, p_service_daily_cap;
            return;
        end if;
    end if;

    return query select 'ok'::text, v_used, v_quota;
end;
$$;

revoke execute on all functions in schema aegis from public;
