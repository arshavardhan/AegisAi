-- AegisAI cloud schema.
--
-- Everything lives in the private schema "aegis", which is not exposed
-- through the Supabase Data API. Browsers only use Supabase Auth; all data
-- access goes through the AegisAI API, which checks workspace membership.
-- Row level security is enabled without policies as a second barrier.

create schema aegis;
revoke all on schema aegis from public;

create table aegis.plans (
    id text primary key,
    name text not null,
    position smallint not null,
    claims_quota bigint not null check (claims_quota >= 0),
    predictions_quota bigint not null check (predictions_quota >= 0),
    records_quota bigint not null check (records_quota >= 0),
    requests_per_minute integer not null check (requests_per_minute > 0),
    max_monitors integer not null check (max_monitors >= 0),
    -- Set by "python -m aegis.cloud.admin connect-plan". The price is copied
    -- from Razorpay so that the price shown is the price charged.
    razorpay_plan_id text unique,
    price_minor bigint,
    currency text,
    check (razorpay_plan_id is null or (price_minor > 0 and currency is not null))
);

insert into aegis.plans
    (id, name, position, claims_quota, predictions_quota, records_quota, requests_per_minute, max_monitors)
values
    ('free', 'Free', 0, 25, 10000, 10000, 30, 2),
    ('pro', 'Pro', 1, 1000, 1000000, 1000000, 300, 25),
    ('business', 'Business', 2, 10000, 10000000, 10000000, 1200, 200);

create table aegis.workspaces (
    id uuid primary key default gen_random_uuid(),
    name text not null check (char_length(name) between 1 and 80),
    plan_id text not null default 'free' references aegis.plans (id),
    created_at timestamptz not null default now()
);
create index workspaces_plan_id_idx on aegis.workspaces (plan_id);

create table aegis.members (
    workspace_id uuid not null references aegis.workspaces (id) on delete cascade,
    user_id uuid not null references auth.users (id) on delete cascade,
    role text not null check (role in ('owner', 'member')),
    created_at timestamptz not null default now(),
    primary key (workspace_id, user_id)
);
create index members_user_id_idx on aegis.members (user_id);
-- One owned workspace per user, so the free plan cannot be multiplied.
create unique index members_one_owned_idx on aegis.members (user_id) where role = 'owner';

create table aegis.api_keys (
    id uuid primary key default gen_random_uuid(),
    workspace_id uuid not null references aegis.workspaces (id) on delete cascade,
    name text not null check (char_length(name) between 1 and 80),
    prefix text not null,
    key_hash bytea not null unique,
    created_at timestamptz not null default now(),
    last_used_at timestamptz,
    revoked_at timestamptz
);
create index api_keys_workspace_id_idx on aegis.api_keys (workspace_id);

create table aegis.usage_counters (
    workspace_id uuid not null references aegis.workspaces (id) on delete cascade,
    period date not null,
    metric text not null check (metric in ('claims', 'predictions', 'records')),
    used bigint not null default 0,
    primary key (workspace_id, period, metric)
);

create table aegis.rate_windows (
    workspace_id uuid primary key references aegis.workspaces (id) on delete cascade,
    window_start timestamptz not null,
    requests integer not null
);

-- Total across all workspaces, to cap spending on the AI provider.
create table aegis.service_counters (
    day date not null,
    metric text not null,
    used bigint not null default 0,
    primary key (day, metric)
);

create table aegis.monitors (
    id uuid primary key default gen_random_uuid(),
    workspace_id uuid not null references aegis.workspaces (id) on delete cascade,
    kind text not null check (kind in ('predictions', 'records')),
    name text not null check (char_length(name) between 1 and 80),
    config jsonb not null,
    created_at timestamptz not null default now()
);
create index monitors_workspace_id_idx on aegis.monitors (workspace_id, created_at desc);

create table aegis.monitor_hours (
    monitor_id uuid not null references aegis.monitors (id) on delete cascade,
    hour timestamptz not null,
    total bigint not null,
    flagged bigint not null,
    primary key (monitor_id, hour)
);

-- Histogram of live values per field and hour. Its size depends on the
-- number of fields, not on traffic, so drift stays cheap at any volume.
create table aegis.monitor_bins (
    monitor_id uuid not null references aegis.monitors (id) on delete cascade,
    hour timestamptz not null,
    field smallint not null,
    bin smallint not null,
    n bigint not null,
    primary key (monitor_id, hour, field, bin)
);

create table aegis.checks (
    id bigint generated always as identity primary key,
    workspace_id uuid not null references aegis.workspaces (id) on delete cascade,
    monitor_id uuid references aegis.monitors (id) on delete cascade,
    -- Set for claims. Google's terms allow showing a search-grounded answer
    -- only to the person who asked for it.
    user_id uuid references auth.users (id) on delete cascade,
    kind text not null check (kind in ('claim', 'prediction', 'record')),
    outcome text not null,
    subject text not null,
    details jsonb not null,
    created_at timestamptz not null default now()
);
create index checks_workspace_idx on aegis.checks (workspace_id, id desc);
create index checks_monitor_id_idx on aegis.checks (monitor_id) where monitor_id is not null;
create index checks_user_id_idx on aegis.checks (user_id) where user_id is not null;
create index checks_created_at_idx on aegis.checks using brin (created_at);

create table aegis.subscriptions (
    id text primary key,
    workspace_id uuid not null references aegis.workspaces (id) on delete cascade,
    plan_id text not null references aegis.plans (id),
    status text not null,
    checkout_url text not null,
    checkout_expires_at timestamptz not null,
    current_end timestamptz,
    cancel_at_cycle_end boolean not null default false,
    last_event_at timestamptz not null default 'epoch',
    created_at timestamptz not null default now()
);
create index subscriptions_plan_id_idx on aegis.subscriptions (plan_id);
create index subscriptions_workspace_id_idx on aegis.subscriptions (workspace_id);
create unique index subscriptions_one_open_idx on aegis.subscriptions (workspace_id)
    where status in ('created', 'authenticated', 'active', 'pending', 'halted', 'paused');

create table aegis.billing_events (
    id text primary key,
    event text not null,
    received_at timestamptz not null default now()
);

do $$
declare
    t record;
begin
    for t in select tablename from pg_tables where schemaname = 'aegis' loop
        execute format('alter table aegis.%I enable row level security', t.tablename);
    end loop;
end;
$$;

-- Count one request and reserve quota in a single round trip.
-- Row locks make this exact however many API instances run at once.
create function aegis.consume(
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
    v_minute timestamptz := date_trunc('minute', now());
    v_today date := (now() at time zone 'utc')::date;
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
    end;

    insert into aegis.usage_counters as u (workspace_id, period, metric)
    values (p_workspace_id, date_trunc('month', v_today)::date, p_metric)
    on conflict do nothing;

    update aegis.usage_counters u
    set used = u.used + p_amount
    where u.workspace_id = p_workspace_id
      and u.period = date_trunc('month', v_today)::date
      and u.metric = p_metric
      and u.used + p_amount <= v_quota
    returning u.used into v_used;

    if v_used is null then
        select u.used into v_used
        from aegis.usage_counters u
        where u.workspace_id = p_workspace_id
          and u.period = date_trunc('month', v_today)::date
          and u.metric = p_metric;
        return query select 'quota_exceeded'::text, v_used, v_quota;
        return;
    end if;

    if p_service_daily_cap is not null then
        insert into aegis.service_counters as s (day, metric, used)
        values (v_today, p_metric, p_amount)
        on conflict (day, metric) do update set used = s.used + excluded.used
        returning s.used into v_used;
        if v_used > p_service_daily_cap then
            update aegis.service_counters s set used = s.used - p_amount
            where s.day = v_today and s.metric = p_metric;
            perform aegis.refund(p_workspace_id, p_metric, p_amount);
            return query select 'service_busy'::text, v_used, p_service_daily_cap;
            return;
        end if;
        select u.used into v_used
        from aegis.usage_counters u
        where u.workspace_id = p_workspace_id
          and u.period = date_trunc('month', v_today)::date
          and u.metric = p_metric;
    end if;

    return query select 'ok'::text, v_used, v_quota;
end;
$$;

create function aegis.refund(p_workspace_id uuid, p_metric text, p_amount integer)
returns void
language sql
set search_path = ''
as $$
    update aegis.usage_counters
    set used = greatest(used - p_amount, 0)
    where workspace_id = p_workspace_id
      and period = date_trunc('month', now() at time zone 'utc')::date
      and metric = p_metric;
$$;

-- Delete data past its retention period.
create function aegis.purge(p_checks interval default '90 days', p_history interval default '90 days')
returns void
language sql
set search_path = ''
as $$
    delete from aegis.checks where created_at < now() - p_checks;
    delete from aegis.monitor_bins where hour < now() - p_history;
    delete from aegis.monitor_hours where hour < now() - p_history;
    delete from aegis.service_counters where day < current_date - 90;
    delete from aegis.billing_events where received_at < now() - interval '180 days';
$$;

revoke execute on all functions in schema aegis from public;

-- Run the purge every night where pg_cron is available, as on Supabase.
do $$
begin
    if exists (select from pg_available_extensions where name = 'pg_cron') then
        create extension if not exists pg_cron;
        perform cron.schedule('aegis-purge', '17 20 * * *', 'select aegis.purge()');
    end if;
end;
$$;
