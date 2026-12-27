-- Checks and monitors for the answers of AI systems.

alter table aegis.plans
    add column answers_quota bigint not null default 0 check (answers_quota >= 0);

update aegis.plans set answers_quota = 1000 where id = 'free';
update aegis.plans set answers_quota = 100000 where id = 'pro';
update aegis.plans set answers_quota = 1000000 where id = 'business';

alter table aegis.usage_counters drop constraint usage_counters_metric_check;
alter table aegis.usage_counters add constraint usage_counters_metric_check
    check (metric in ('claims', 'predictions', 'records', 'investigations', 'trainings', 'answers'));

alter table aegis.monitors drop constraint monitors_kind_check;
alter table aegis.monitors add constraint monitors_kind_check
    check (kind in ('predictions', 'records', 'answers'));

alter table aegis.checks drop constraint checks_kind_check;
alter table aegis.checks add constraint checks_kind_check
    check (kind in ('claim', 'prediction', 'record', 'answer'));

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

    -- The quota of metric "answers" is the column "answers_quota", and so on.
    v_quota := (to_jsonb(v_plan) ->> (p_metric || '_quota'))::bigint;
    if v_quota is null then
        raise exception 'unknown metric %', p_metric;
    end if;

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
